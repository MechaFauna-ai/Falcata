/*!
 * Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#include "parser.hpp"

#if __has_include("fast_double_parser.h")
#include "fast_double_parser.h"
#else
#include <Falcata/utils/fast_double_parser.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace Falcata {

void GetStatistic(const char* str, int* comma_cnt, int* tab_cnt, int* colon_cnt) {
  *comma_cnt = 0;
  *tab_cnt = 0;
  *colon_cnt = 0;
  for (int i = 0; str[i] != '\0'; ++i) {
    if (str[i] == ',') {
      ++(*comma_cnt);
    } else if (str[i] == '\t') {
      ++(*tab_cnt);
    } else if (str[i] == ':') {
      ++(*colon_cnt);
    }
  }
}

/*!
 * \brief a sampled line without its surrounding spaces and line breaks. Tabs stay: Common::Trim also stripped them,
 *        so a TSV line whose first or last field is empty lost a tab, and the format sniffer saw a different column
 *        count on that line and rejected the file ("Unknown format of training data")
 */
static std::string TrimSampledLine(const std::string& line) {
  const char* const blanks = " \f\n\r\v";
  const size_t end = line.find_last_not_of(blanks);
  if (end == std::string::npos) {
    return std::string();
  }
  const size_t begin = line.find_first_not_of(blanks);
  return line.substr(begin, end - begin + 1);
}

/*!
 * \brief fields of a CSV/TSV line: its delimiters plus one, as GetDataType counts the columns and the parsers read
 *        them. Common::Split drops empty tokens, so a line with a missing value counted one field short: a predict
 *        file whose first line has a missing value was taken to carry a label column (and refused for its shape)
 */
static int CountFields(const std::string& line, char delimiter) {
  return static_cast<int>(std::count(line.begin(), line.end(), delimiter)) + 1;
}

int GetLabelIdxForLibsvm(const std::string& str, int num_features, int label_idx) {
  if (num_features <= 0) {
    return label_idx;
  }
  auto str2 = Common::Trim(str);
  auto pos_space = str2.find_first_of(" \f\n\r\t\v");
  auto pos_colon = str2.find_first_of(":");
  if (pos_space == std::string::npos || pos_space < pos_colon) {
    return label_idx;
  } else {
    return -1;
  }
}

int GetLabelIdxForTSV(const std::string& str, int num_features, int label_idx) {
  if (num_features <= 0) {
    return label_idx;
  }
  if (CountFields(str, '\t') == num_features) {
    return -1;
  } else {
    return label_idx;
  }
}

int GetLabelIdxForCSV(const std::string& str, int num_features, int label_idx) {
  if (num_features <= 0) {
    return label_idx;
  }
  if (CountFields(str, ',') == num_features) {
    return -1;
  } else {
    return label_idx;
  }
}

enum DataType {
  INVALID,
  CSV,
  TSV,
  LIBSVM
};

void GetLine(std::stringstream* ss, std::string* line, const VirtualFileReader* reader, std::vector<char>* buffer, size_t buffer_size) {
  std::getline(*ss, *line);
  while (ss->eof()) {
    size_t read_len = reader->Read(buffer->data(), buffer_size);
    if (read_len <= 0) {
      break;
    }
    ss->clear();
    ss->str(std::string(buffer->data(), read_len));
    std::string tmp;
    std::getline(*ss, tmp);
    *line += tmp;
  }
}

std::vector<std::string> ReadKLineFromFile(const char* filename, bool header, int k) {
  auto reader = VirtualFileReader::Make(filename);
  if (!reader->Init()) {
    Log::Fatal("Data file %s doesn't exist.", filename);
  }
  std::vector<std::string> ret;
  std::string cur_line;
  const size_t buffer_size = 1024 * 1024;
  auto buffer = std::vector<char>(buffer_size);
  size_t read_len = reader->Read(buffer.data(), buffer_size);
  if (read_len <= 0) {
    Log::Fatal("Data file %s couldn't be read.", filename);
  }
  std::string read_str = std::string(buffer.data(), read_len);
  if (read_str.compare(0, 3, "\xEF\xBB\xBF") == 0) {
    read_str.erase(0, 3);  // UTF-8 byte order mark, as TextReader skips it
  }
  std::stringstream tmp_file(read_str);
  if (header) {
    if (!tmp_file.eof()) {
      GetLine(&tmp_file, &cur_line, reader.get(), &buffer, buffer_size);
    }
  }
  for (int i = 0; i < k; ++i) {
    if (!tmp_file.eof()) {
      GetLine(&tmp_file, &cur_line, reader.get(), &buffer, buffer_size);
      cur_line = TrimSampledLine(cur_line);
      if (!cur_line.empty()) {
        ret.push_back(cur_line);
      }
    } else {
      break;
    }
  }
  if (ret.empty()) {
    Log::Fatal("Data file %s should have at least one line.", filename);
  } else if (ret.size() == 1) {
    Log::Warning("Data file %s only has one line.", filename);
  }
  return ret;
}

int GetNumColFromLIBSVMFile(const char* filename, bool header) {
  auto reader = VirtualFileReader::Make(filename);
  if (!reader->Init()) {
    Log::Fatal("Data file %s doesn't exist.", filename);
  }
  std::string cur_line;
  const size_t buffer_size = 1024 * 1024;
  auto buffer = std::vector<char>(buffer_size);
  size_t read_len = reader->Read(buffer.data(), buffer_size);
  if (read_len <= 0) {
    Log::Fatal("Data file %s couldn't be read.", filename);
  }
  std::string read_str = std::string(buffer.data(), read_len);
  if (read_str.compare(0, 3, "\xEF\xBB\xBF") == 0) {
    read_str.erase(0, 3);  // UTF-8 byte order mark, as TextReader skips it
  }
  std::stringstream tmp_file(read_str);
  if (header) {
    if (!tmp_file.eof()) {
      GetLine(&tmp_file, &cur_line, reader.get(), &buffer, buffer_size);
    }
  }
  int max_col_idx = 0;
  bool has_feature = false;
  int max_line_idx = 0;
  const int stop_round = 1 << 7;
  const int max_line = 1 << 13;
  for (int i = 0; i < max_line; ++i) {
    if (!tmp_file.eof()) {
      GetLine(&tmp_file, &cur_line, reader.get(), &buffer, buffer_size);
      cur_line = Common::Trim(cur_line);
      auto colon_pos = cur_line.find_last_of(":");
      auto space_pos = cur_line.find_last_of(" \f\t\v");
      // the index token sits between the last separator and the last colon
      // (npos + 1 == 0 when the line has a single token)
      auto sub_str = colon_pos == std::string::npos || colon_pos <= space_pos + 1
                         ? std::string()
                         : cur_line.substr(space_pos + 1, colon_pos - space_pos - 1);
      int cur_idx = 0;
      if (colon_pos != std::string::npos) {
        AtoiLibSVMIndex(sub_str.c_str(), &cur_idx);
        has_feature = true;
      }
      if (cur_idx > max_col_idx) {
        max_col_idx = cur_idx;
        max_line_idx = i;
      }
      if (i - max_line_idx >= stop_round) {
        break;
      }
    } else {
      break;
    }
  }
  // a file whose only feature is index 0 is valid (max_col_idx 0, one column); only a file without any
  // "index:value" token has no feature (this used to be CHECK_GT(max_col_idx, 0), which rejected the former)
  if (!has_feature) {
    Log::Fatal("LibSVM data file %s has no feature (no index:value token in its first lines)", filename);
  }
  return max_col_idx;
}

DataType GetDataType(const char* filename, bool header,
                     const std::vector<std::string>& lines, int* num_col) {
  DataType type = DataType::INVALID;
  if (lines.empty()) {
    return type;
  }
  int comma_cnt = 0;
  int tab_cnt = 0;
  int colon_cnt = 0;
  GetStatistic(lines[0].c_str(), &comma_cnt, &tab_cnt, &colon_cnt);
  size_t num_lines = lines.size();
  if (num_lines == 1) {
    if (colon_cnt > 0) {
      type = DataType::LIBSVM;
    } else if (tab_cnt > 0) {
      type = DataType::TSV;
    } else if (comma_cnt > 0) {
      type = DataType::CSV;
    }
  } else {
    int comma_cnt2 = 0;
    int tab_cnt2 = 0;
    int colon_cnt2 = 0;
    GetStatistic(lines[1].c_str(), &comma_cnt2, &tab_cnt2, &colon_cnt2);
    if (colon_cnt > 0 || colon_cnt2 > 0) {
      type = DataType::LIBSVM;
    } else if (tab_cnt == tab_cnt2 && tab_cnt > 0) {
      type = DataType::TSV;
    } else if (comma_cnt == comma_cnt2 && comma_cnt > 0) {
      type = DataType::CSV;
    } else if (comma_cnt == 0 && tab_cnt == 0 && comma_cnt2 == 0 && tab_cnt2 == 0) {
      // label-only lines are LibSVM rows without any nonzero feature (common in sparse data): when the first two
      // rows are such rows, look for an index:value token further down instead of rejecting the file
      for (size_t i = 2; i < num_lines; ++i) {
        GetStatistic(lines[i].c_str(), &comma_cnt2, &tab_cnt2, &colon_cnt2);
        if (comma_cnt2 > 0 || tab_cnt2 > 0) {
          break;
        }
        if (colon_cnt2 > 0) {
          type = DataType::LIBSVM;
          break;
        }
      }
    }
    if (type == DataType::TSV || type == DataType::CSV) {
      // valid the type
      for (size_t i = 2; i < num_lines; ++i) {
        GetStatistic(lines[i].c_str(), &comma_cnt2, &tab_cnt2, &colon_cnt2);
        if (type == DataType::TSV && tab_cnt2 != tab_cnt) {
          type = DataType::INVALID;
          break;
        } else if (type == DataType::CSV && comma_cnt != comma_cnt2) {
          type = DataType::INVALID;
          break;
        }
      }
    }
  }
  if (type == DataType::LIBSVM) {
    int max_col_idx = GetNumColFromLIBSVMFile(filename, header);
    *num_col = max_col_idx + 1;
  } else if (type == DataType::CSV) {
    *num_col = comma_cnt + 1;
  } else if (type == DataType::TSV) {
    *num_col = tab_cnt + 1;
  }
  return type;
}

// parser factory implementation.
ParserFactory& ParserFactory::getInstance() {
  static ParserFactory factory;
  return factory;
}

void ParserFactory::Register(std::string class_name, std::function<Parser*(std::string)> m_objc) {
  if (m_objc) {
    object_map_.insert(
        std::map<std::string, std::function<Parser*(std::string)>>::value_type(class_name, m_objc));
  }
}

Parser* ParserFactory::getObject(std::string class_name, std::string config_str) {
  std::map<std::string, std::function<Parser*(std::string)>>::const_iterator iter =
      object_map_.find(class_name);
  if (iter != object_map_.end()) {
    return iter->second(config_str);
  } else {
    Log::Fatal("Cannot find parser class '%s', please register first or check config format.", class_name.c_str());
    return nullptr;
  }
}

/*!
 * \brief precise_float_parser's value parser for text data: numbers go through fast_double_parser (strtod for what
 *        it does not take: inf, nan, leading spaces, out-of-range values), exactly as Common::AtofPrecise. Everything
 *        else reads as with the default parser: a token that is not a number (an empty field, NA, null) goes to
 *        Common::Atof, which reads the missing-value tokens as NaN and refuses an unknown token, and the spaces after
 *        a value are skipped. AtofPrecise alone refused empty fields and NA/null and stopped before trailing spaces,
 *        so a file the default parser loads failed with "no conversion to double" or "Input format error".
 */
static const char* AtofPreciseText(const char* p, double* out) {
  const char* end = fast_double_parser::parse_number(p, out);
  if (end == nullptr) {
    char* end2 = nullptr;
    errno = 0;  // strtod reports overflow and underflow through errno only
    const double value = std::strtod(p, &end2);
    if (end2 == p) {
      return Common::Atof(p, out);
    }
    if (errno == ERANGE) {
      Log::Warning("convert to double got underflow or overflow: %s", p);
    }
    *out = value;
    end = end2;
  }
  while (*end == ' ') {
    ++end;
  }
  return end;
}

/*!
 * \brief fails if filename starts with token, the mark of a binary Dataset file (save_binary). Such a file is only ever
 *        loaded by DatasetLoader. Read as text, e.g. to predict the init score of a Dataset built from one, its stored
 *        values went through the format sniffer (or a custom parser), and the error depended on those bytes: "Unknown
 *        format", a LibSVM index error, or a wrong feature count after a successful "parse".
 */
static void RefuseBinaryDatasetFile(const char* filename, const char* token) {
  auto reader = VirtualFileReader::Make(filename);
  const std::string expected(token);
  std::vector<char> head(expected.size());
  if (reader->Init() && reader->Read(head.data(), head.size()) == head.size() &&
      std::string(head.data(), head.size()) == expected) {
    Log::Fatal("%s is a binary Dataset file, which can only be loaded as a Dataset, not read as text data "
               "(for example to predict on it)", filename);
  }
}

Parser* Parser::CreateParser(const char* filename, bool header, int num_features, int label_idx, bool precise_float_parser) {
  RefuseBinaryDatasetFile(filename, Dataset::binary_file_token);
  const int n_read_line = 32;
  auto lines = ReadKLineFromFile(filename, header, n_read_line);
  int num_col = 0;
  DataType type = GetDataType(filename, header, lines, &num_col);
  if (type == DataType::INVALID) {
    Log::Fatal("Unknown format of training data. Only CSV, TSV, and LibSVM (zero-based) formatted text files are supported.");
  }
  std::unique_ptr<Parser> ret;
  int output_label_index = -1;
  AtofFunc atof = precise_float_parser ? AtofPreciseText : Common::Atof;
  if (type == DataType::LIBSVM) {
    output_label_index = GetLabelIdxForLibsvm(lines[0], num_features, label_idx);
    ret.reset(new LibSVMParser(output_label_index, num_col, atof));
  } else if (type == DataType::TSV) {
    output_label_index = GetLabelIdxForTSV(lines[0], num_features, label_idx);
    ret.reset(new TSVParser(output_label_index, num_col, atof));
  } else if (type == DataType::CSV) {
    output_label_index = GetLabelIdxForCSV(lines[0], num_features, label_idx);
    ret.reset(new CSVParser(output_label_index, num_col, atof));
  }
  // a label column past the last one was accepted when it was exactly one past (the loader's range check compares
  // against the feature count, which then includes every column): every label read as 0. Training data only: a
  // prediction file (num_features > 0) need not carry the label.
  if (num_features <= 0 && (type == DataType::CSV || type == DataType::TSV) && output_label_index >= num_col) {
    Log::Fatal("label_column %d is out of range: the data file %s has %d columns", output_label_index, filename, num_col);
  }

  if (output_label_index < 0 && label_idx >= 0) {
    Log::Info("Data file %s doesn't contain a label column.", filename);
  }
  return ret.release();
}

Parser* Parser::CreateParser(const char* filename, bool header, int num_features, int label_idx, bool precise_float_parser, std::string parser_config_str) {
  // customized parser add-on.
  if (!parser_config_str.empty()) {
    RefuseBinaryDatasetFile(filename, Dataset::binary_file_token);
    std::unique_ptr<Parser> ret;
    std::string class_name = Common::GetFromParserConfig(parser_config_str, "className");
    Log::Info("Custom parser class name: %s", class_name.c_str());
    Parser* p = ParserFactory::getInstance().getObject(class_name, parser_config_str);
    ret.reset(p);
    return ret.release();
  }
  return CreateParser(filename, header, num_features, label_idx, precise_float_parser);
}

std::string Parser::GenerateParserConfigStr(const char* filename, const char* parser_config_filename, bool header, int label_idx) {
  // a parser config the user names must exist: TextReader reads a missing file as empty, and the data was then parsed
  // with the default parser instead of the configured one, without a word
  if (parser_config_filename != nullptr && parser_config_filename[0] != '\0' &&
      !VirtualFileReader::Make(parser_config_filename)->Init()) {
    Log::Fatal("Could not open parser config file %s", parser_config_filename);
  }
  TextReader<data_size_t> parser_config_reader(parser_config_filename, false);
  parser_config_reader.ReadAllLines();
  std::string parser_config_str = parser_config_reader.JoinedLines();
  if (!parser_config_str.empty()) {
    // save header to parser config in case needed.
    if (header && Common::GetFromParserConfig(parser_config_str, "header").empty()) {
      TextReader<data_size_t> text_reader(filename, header);
      parser_config_str = Common::SaveToParserConfig(parser_config_str, "header", text_reader.first_line());
    }
    // save label id to parser config in case needed.
    if (Common::GetFromParserConfig(parser_config_str, "labelId").empty()) {
      parser_config_str = Common::SaveToParserConfig(parser_config_str, "labelId", std::to_string(label_idx));
    }
  }
  return parser_config_str;
}
}  // namespace Falcata
