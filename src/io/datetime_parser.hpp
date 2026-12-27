/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_SRC_IO_DATETIME_PARSER_HPP_
#define FALCATA_SRC_IO_DATETIME_PARSER_HPP_

#include <cstdint>

namespace Falcata {

constexpr int32_t kDatetimeFormatNone = 0;
constexpr int32_t kDatetimeFormatYMD = 1;  // YYYY-MM-DD or YYYY/MM/DD
constexpr int32_t kDatetimeFormatDMY = 2;  // DD-MM-YYYY or DD/MM/YYYY
constexpr int32_t kDatetimeFormatMDY = 3;  // MM-DD-YYYY or MM/DD/YYYY
constexpr int32_t kDatetimeNumFeatures = 6;  // [epoch_days, year, month, day, day_of_week, day_of_year]

/*!
 * \brief Detect and/or parse a column of UTF-8 datetime strings natively in C++.
 *
 * When ``format_hint == 0``, auto-detects the date format (requiring >= 85% valid calendar
 * dates in [1900, 2150], >= 4 valid rows, and >= 2 distinct dates); sets ``*out_detected_format``
 * to 0 if the column is not a datetime column (leaving ``out_features`` untouched).
 * When ``format_hint`` is 1, 2, or 3, parses all ``n_rows`` entries with that fixed format into
 * row-major ``out_features`` (``n_rows x 6``), writing NaN for null/empty/unparseable entries.
 */
void ParseDatetimeStringsColumn(const char* const* strings,
                                int64_t n_rows,
                                int32_t format_hint,
                                int32_t* out_detected_format,
                                double* out_features,
                                int64_t out_len);

}  // namespace Falcata

#endif  // FALCATA_SRC_IO_DATETIME_PARSER_HPP_
