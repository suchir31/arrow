// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

#include "arrow/flight/sql/odbc/odbc_impl/util.h"

#include "arrow/flight/sql/odbc/odbc_impl/accessors/types.h"
#include "arrow/flight/sql/odbc/odbc_impl/calendar_utils.h"
#include "arrow/flight/sql/odbc/odbc_impl/flight_sql_result_set_accessors.h"

#include "arrow/compute/initialize.h"
#include "arrow/testing/builder.h"
#include "arrow/testing/gtest_util.h"
#include "arrow/testing/util.h"
#include "arrow/util/checked_cast.h"
#include "arrow/util/decimal.h"
#include "arrow/util/time.h"
#include "gtest/gtest.h"

namespace arrow::flight::sql::odbc {

using util::ConvertSqlPatternToRegexString;
using util::ConvertToDBMSVer;

// A global test "environment", to ensure Arrow compute kernel functions are registered

class ComputeKernelEnvironment : public ::testing::Environment {
 public:
  void SetUp() override { ASSERT_OK(arrow::compute::Initialize()); }
};

::testing::Environment* kernel_env =
    ::testing::AddGlobalTestEnvironment(new ComputeKernelEnvironment);

void AssertConvertedArray(const std::shared_ptr<Array>& expected_array,
                          const std::shared_ptr<Array>& converted_array, uint64_t size,
                          Type::type arrow_type) {
  ASSERT_EQ(converted_array->type_id(), arrow_type);
  ASSERT_EQ(converted_array->length(), size);
  ASSERT_EQ(expected_array->ToString(), converted_array->ToString());
}

std::shared_ptr<Array> convertArray(const std::shared_ptr<Array>& original_array,
                                    CDataType c_type) {
  auto converter = util::GetConverter(original_array->type_id(), c_type);
  return converter(original_array);
}

void TestArrayConversion(const std::vector<std::string>& input,
                         const std::shared_ptr<Array>& expected_array, CDataType c_type,
                         Type::type arrow_type) {
  std::shared_ptr<Array> original_array;
  ArrayFromVector<StringType, std::string>(input, &original_array);

  auto converted_array = convertArray(original_array, c_type);

  AssertConvertedArray(expected_array, converted_array, input.size(), arrow_type);
}

// The converted timestamp must keep the unit of the time array: today's date plus
// the time of day, with the input values otherwise untouched. If is_valid is not
// empty, it marks the null slots of the input, which must stay null.
template <typename TimeArrowType>
void TestTimeToTimestampConversion(
    const std::shared_ptr<DataType>& time_type,
    const std::vector<typename TimeArrowType::c_type>& input,
    const std::vector<bool>& is_valid = {}) {
  const auto unit = arrow::internal::checked_cast<const TimeType&>(*time_type).unit();

  std::shared_ptr<Array> original_array;
  if (is_valid.empty()) {
    ArrayFromVector<TimeArrowType, typename TimeArrowType::c_type>(time_type, input,
                                                                   &original_array);
  } else {
    ArrayFromVector<TimeArrowType, typename TimeArrowType::c_type>(
        time_type, is_valid, input, &original_array);
  }

  const auto seconds_from_epoch = GetTodayTimeFromEpoch();
  const int64_t units_per_second =
      arrow::util::GetTimestampConversion(TimeUnit::SECOND, unit).second;
  std::vector<int64_t> expected_data;
  expected_data.reserve(input.size());
  for (const auto& item : input) {
    expected_data.emplace_back(item + seconds_from_epoch * units_per_second);
  }

  std::shared_ptr<Array> expected;
  if (is_valid.empty()) {
    ArrayFromVector<TimestampType, int64_t>(timestamp(unit), expected_data, &expected);
  } else {
    ArrayFromVector<TimestampType, int64_t>(timestamp(unit), is_valid, expected_data,
                                            &expected);
  }

  auto converted_array = convertArray(original_array, CDataType_TIMESTAMP);

  ASSERT_TRUE(converted_array->type()->Equals(*timestamp(unit)))
      << converted_array->type()->ToString();
  ASSERT_EQ(expected->null_count(), converted_array->null_count());
  AssertConvertedArray(expected, converted_array, input.size(), Type::TIMESTAMP);
}

// 12:34:56 and 23:59:59, with as many fractional digits as the unit allows.
TEST(Utils, Time32SecondsToTimeStampArray) {
  TestTimeToTimestampConversion<Time32Type>(time32(TimeUnit::SECOND), {45296, 86399});
}

TEST(Utils, Time32MillisToTimeStampArray) {
  TestTimeToTimestampConversion<Time32Type>(time32(TimeUnit::MILLI),
                                            {45296123, 86399999});
}

TEST(Utils, Time64MicrosToTimeStampArray) {
  TestTimeToTimestampConversion<Time64Type>(time64(TimeUnit::MICRO),
                                            {45296123456, 86399999999});
}

TEST(Utils, Time64NanosToTimeStampArray) {
  TestTimeToTimestampConversion<Time64Type>(time64(TimeUnit::NANO),
                                            {45296123456789, 86399999999999});
}

TEST(Utils, TimeWithNullsToTimeStampArray) {
  TestTimeToTimestampConversion<Time32Type>(time32(TimeUnit::MILLI),
                                            {45296123, 0, 86399999}, {true, false, true});
  TestTimeToTimestampConversion<Time64Type>(
      time64(TimeUnit::NANO), {45296123456789, 0, 86399999999999}, {true, false, true});
}

// Midnight is the start of today, i.e. a time of day of zero.
TEST(Utils, MidnightTimeToTimeStampArray) {
  TestTimeToTimestampConversion<Time32Type>(time32(TimeUnit::SECOND), {0});
  TestTimeToTimestampConversion<Time32Type>(time32(TimeUnit::MILLI), {0});
  TestTimeToTimestampConversion<Time64Type>(time64(TimeUnit::MICRO), {0});
  TestTimeToTimestampConversion<Time64Type>(time64(TimeUnit::NANO), {0});
}

TEST(Utils, EmptyTimeToTimeStampArray) {
  TestTimeToTimestampConversion<Time32Type>(time32(TimeUnit::MILLI), {});
  TestTimeToTimestampConversion<Time64Type>(time64(TimeUnit::NANO), {});
}

TEST(Utils, StringToDateArray) {
  std::shared_ptr<Array> expected;
  ArrayFromVector<Date64Type, int64_t>({1579489200000, 1646881200000}, &expected);

  TestArrayConversion({"2020-01-20", "2022-03-10"}, expected, CDataType_DATE,
                      Type::DATE64);
}

TEST(Utils, StringToTimeArray) {
  std::shared_ptr<Array> expected;
  ArrayFromVector<Time64Type, int64_t>(time64(TimeUnit::MICRO),
                                       {36000000000, 43200000000}, &expected);

  TestArrayConversion({"10:00", "12:00"}, expected, CDataType_TIME, Type::TIME64);
}

// Decimal types narrower than decimal128. The values include the largest magnitude of
// each precision.
struct NarrowDecimalCase {
  std::shared_ptr<DataType> type;
  // Has the same width as type.
  std::shared_ptr<DataType> unscaled_type;
  std::string unscaled_json;
  std::string expected_json;
};

std::vector<NarrowDecimalCase> NarrowDecimalCases() {
  return {
      {decimal32(9, 2), int32(), "[123, -456, null, 999999999, -999999999]",
       R"(["1.23", "-4.56", null, "9999999.99", "-9999999.99"])"},
      {decimal32(9, -2), int32(), "[123, null, -999999999]",
       R"(["1.23E+4", null, "-9.99999999E+10"])"},
      {decimal32(5, 0), int32(), "[]", "[]"},
      {decimal64(18, 3), int64(),
       "[1234, -5678, null, 999999999999999999, -999999999999999999]",
       R"(["1.234", "-5.678", null, "999999999999999.999", "-999999999999999.999"])"},
      {decimal64(18, -3), int64(), "[123, null, -999999999999999999]",
       R"(["1.23E+5", null, "-9.99999999999999999E+20"])"},
      {decimal64(12, 0), int64(), "[]", "[]"},
  };
}

// Calls check(array, expected) for each case, whole and sliced, where expected holds
// the values of array as strings.
template <typename Check>
void ForEachNarrowDecimalArray(Check&& check) {
  for (const auto& test_case : NarrowDecimalCases()) {
    ASSERT_OK_AND_ASSIGN(auto array,
                         ArrayFromJSON(test_case.unscaled_type, test_case.unscaled_json)
                             ->View(test_case.type));
    ASSERT_OK(array->ValidateFull());
    auto expected = ArrayFromJSON(utf8(), test_case.expected_json);
    for (int64_t offset : {0, 1}) {
      if (offset > array->length()) continue;
      ARROW_SCOPED_TRACE("type = ", *test_case.type, ", offset = ", offset);
      check(array->Slice(offset), expected->Slice(offset));
    }
  }
}

// Reads a whole array through the accessor for SQL_C_NUMERIC, as strings.
std::shared_ptr<Array> ReadNumericAsStrings(const std::shared_ptr<Array>& array) {
  const int32_t precision = util::GetDecimalTypePrecision(array->type());
  const int32_t scale = util::GetDecimalTypeScale(array->type());
  const auto length = static_cast<size_t>(array->length());
  std::vector<NUMERIC_STRUCT> buffer(length);
  std::vector<ssize_t> str_len_buffer(length);
  ColumnBinding binding(CDataType_NUMERIC, precision, scale, buffer.data(), 0,
                        str_len_buffer.data());
  Diagnostics diagnostics("Foo", "Foo", OdbcVersion::V_3);
  int64_t value_offset = 0;
  auto accessor = CreateAccessor(array.get(), CDataType_NUMERIC, nullptr);
  EXPECT_EQ(length, accessor->GetColumnarData(&binding, 0, length, value_offset, false,
                                              diagnostics, nullptr));

  StringBuilder builder;
  for (size_t i = 0; i < length; ++i) {
    if (str_len_buffer[i] == NULL_DATA) {
      ARROW_EXPECT_OK(builder.AppendNull());
      continue;
    }
    EXPECT_EQ(precision, buffer[i].precision);
    EXPECT_EQ(scale, buffer[i].scale);
    Decimal128 value(buffer[i].val);
    if (buffer[i].sign == 0) value.Negate();
    ARROW_EXPECT_OK(builder.Append(value.ToString(buffer[i].scale)));
  }
  return builder.Finish().ValueOrDie();
}

// GH-55888
TEST(Utils, NarrowDecimalTypeMapping) {
  for (const auto& type : {decimal32(9, 2), decimal64(18, 3)}) {
    ARROW_SCOPED_TRACE("type = ", *type);
    EXPECT_EQ(SqlDataType_DECIMAL,
              util::GetDataTypeFromArrowFieldV3(field("f", type), true));
    EXPECT_EQ(CDataType_NUMERIC, util::ConvertArrowTypeToC(type->id(), true));
  }
}

TEST(Utils, NarrowDecimalToNumeric) {
  ForEachNarrowDecimalArray(
      [](const std::shared_ptr<Array>& array, const std::shared_ptr<Array>& expected) {
        ASSERT_TRUE(util::NeedArrayConversion(array->type_id(), CDataType_NUMERIC));
        auto converted = convertArray(array, CDataType_NUMERIC);
        ASSERT_OK(converted->ValidateFull());
        AssertTypeEqual(*decimal128(util::GetDecimalTypePrecision(array->type()),
                                    util::GetDecimalTypeScale(array->type())),
                        *converted->type());
        AssertArraysEqual(*expected, *ReadNumericAsStrings(converted), /*verbose=*/true);
      });
}

TEST(Utils, NarrowDecimalToString) {
  for (CDataType c_type : {CDataType_CHAR, CDataType_WCHAR}) {
    ForEachNarrowDecimalArray(
        [&](const std::shared_ptr<Array>& array, const std::shared_ptr<Array>& expected) {
          ASSERT_TRUE(util::NeedArrayConversion(array->type_id(), c_type));
          auto converted = convertArray(array, c_type);
          ASSERT_OK(converted->ValidateFull());
          AssertArraysEqual(*expected, *converted, /*verbose=*/true);
        });
  }
}

TEST(Utils, ConvertSqlPatternToRegexString) {
  ASSERT_EQ(std::string("XY"), ConvertSqlPatternToRegexString("XY"));
  ASSERT_EQ(std::string("X.Y"), ConvertSqlPatternToRegexString("X_Y"));
  ASSERT_EQ(std::string("X.*Y"), ConvertSqlPatternToRegexString("X%Y"));
  ASSERT_EQ(std::string("X%Y"), ConvertSqlPatternToRegexString("X\\%Y"));
  ASSERT_EQ(std::string("X_Y"), ConvertSqlPatternToRegexString("X\\_Y"));
}

TEST(Utils, ConvertToDBMSVer) {
  ASSERT_EQ(std::string("01.02.0003"), ConvertToDBMSVer("1.2.3"));
  ASSERT_EQ(std::string("01.02.0003.0"), ConvertToDBMSVer("1.2.3.0"));
  ASSERT_EQ(std::string("01.02.0000"), ConvertToDBMSVer("1.2"));
  ASSERT_EQ(std::string("01.00.0000"), ConvertToDBMSVer("1"));
  ASSERT_EQ(std::string("01.02.0000-foo"), ConvertToDBMSVer("1.2-foo"));
  ASSERT_EQ(std::string("01.00.0000-foo"), ConvertToDBMSVer("1-foo"));
  ASSERT_EQ(std::string("10.11.0001-foo"), ConvertToDBMSVer("10.11.1-foo"));
}

}  // namespace arrow::flight::sql::odbc
