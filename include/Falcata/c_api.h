/*!
 * \file c_api.h
 * \copyright Copyright (c) 2016-2026 Microsoft Corporation. All rights reserved.
 *            Copyright (c) 2016-2026 The LightGBM developers. All rights reserved.
 *            Licensed under the MIT License. See LICENSE file in the project root for license information.
 * \note
 * To avoid type conversion on large data, the most of our exposed interface supports both float32 and float64,
 * except the following:
 * 1. gradient and Hessian;
 * 2. current score for training and validation data.
 * .
 * The reason is that they are called frequently, and the type conversion on them may be time-cost.
 */
#ifndef FALCATA_INCLUDE_FALCATA_C_API_H_
#define FALCATA_INCLUDE_FALCATA_C_API_H_

#include <Falcata/arrow.h>
#include <Falcata/export.h>

#ifdef __cplusplus
#include <cstdint>
#include <cstdio>
#include <cstring>
#else
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#endif


typedef void* DatasetHandle;  /*!< \brief Handle of dataset. */
typedef void* BoosterHandle;  /*!< \brief Handle of booster. */
typedef void* FastConfigHandle; /*!< \brief Handle of FastConfig. */
typedef void* ByteBufferHandle; /*!< \brief Handle of ByteBuffer. */
typedef void* DatasetBuilderHandle; /*!< \brief Handle of a chunked device dataset builder. */

#define C_API_DTYPE_FLOAT32 (0)  /*!< \brief float32 (single precision float). */
#define C_API_DTYPE_FLOAT64 (1)  /*!< \brief float64 (double precision float). */
#define C_API_DTYPE_INT32   (2)  /*!< \brief int32. */
#define C_API_DTYPE_INT64   (3)  /*!< \brief int64. */
#define C_API_DTYPE_INT8    (4)  /*!< \brief int8. */
#define C_API_DTYPE_INT16   (5)  /*!< \brief int16. */
#define C_API_DTYPE_UINT8   (6)  /*!< \brief uint8. */
#define C_API_DTYPE_UINT16  (7)  /*!< \brief uint16. */
#define C_API_DTYPE_FLOAT16 (8)  /*!< \brief float16, passed as the raw IEEE 754 half bit patterns. */
#define C_API_DTYPE_UINT32  (9)  /*!< \brief uint32. */
#define C_API_DTYPE_UINT64  (10) /*!< \brief uint64. */
#define C_API_DTYPE_BOOL    (11) /*!< \brief bool (1 byte per element, 0 = false, nonzero = true). */

#define C_API_COLUMN_FLAG_NONE      (0) /*!< \brief No special per-column flags. */
#define C_API_COLUMN_FLAG_NEG_IS_NA (1) /*!< \brief Signed negative values map to missing (NaN), e.g. pandas categorical codes. */

/*! \brief Normal prediction, with transform (if needed). */
#define C_API_PREDICT_NORMAL       (0)
/*! \brief Predict raw score. */
#define C_API_PREDICT_RAW_SCORE    (1)
/*! \brief Predict leaf index. */
#define C_API_PREDICT_LEAF_INDEX   (2)
/*! \brief Predict feature contributions (SHAP values). */
#define C_API_PREDICT_CONTRIB      (3)
/*! \brief Predict pairwise SHAP interaction values (row-major [nrow][K][F+1][F+1], F = model feature count). */
#define C_API_PREDICT_INTERACTIONS (4)

/*! \brief Partial dependence: Friedman (2001) exact tree-based weighted traversal (no background data required). */
#define C_API_PDP_METHOD_RECURSION (0)
/*! \brief Partial dependence: exact empirical average over a background matrix without copying it. */
#define C_API_PDP_METHOD_BRUTE     (1)

#define C_API_VIRTUAL_ENSEMBLE_MEMBERS           (0)  /*!< \brief Predictions of each virtual ensemble member. */
#define C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY (1)  /*!< \brief Aggregated mean & knowledge/data uncertainty. */

#define C_API_MATRIX_TYPE_CSR (0)  /*!< \brief CSR sparse matrix type. */
#define C_API_MATRIX_TYPE_CSC (1)  /*!< \brief CSC sparse matrix type. */

#define C_API_HURDLE_REPORT_ONLY     (0)  /*!< \brief Report excess sign mass, change nothing. */
#define C_API_HURDLE_MEAN_PRESERVING (1)  /*!< \brief Remove excess sign mass and keep the signed mean. */
#define C_API_HURDLE_PROPORTIONAL    (2)  /*!< \brief Divide both sign probabilities by their sum; the signed mean changes. */

#define C_API_FEATURE_IMPORTANCE_SPLIT (0)  /*!< \brief Split type of feature importance. */
#define C_API_FEATURE_IMPORTANCE_GAIN  (1)  /*!< \brief Gain type of feature importance. */

#define C_API_TREES_DF_FLAG_HAS_SPLIT             (1U << 0)  /*!< \brief At least one tree has a split node. */
#define C_API_TREES_DF_FLAG_HAS_SINGLE_NODE_TREE  (1U << 1)  /*!< \brief At least one tree has only a single leaf node. */
#define C_API_TREES_DF_FLAG_HAS_NUMERIC_SPLIT     (1U << 2)  /*!< \brief At least one split node is numerical. */
#define C_API_TREES_DF_FLAG_HAS_CATEGORICAL_SPLIT (1U << 3)  /*!< \brief At least one split node is categorical. */
#define C_API_TREES_DF_FLAG_ALL_WEIGHTS_INT       (1U << 4)  /*!< \brief All non-null node weights are exact JSON integers. */
#define C_API_TREES_DF_FLAG_ALL_VALUES_INT        (1U << 5)  /*!< \brief All node values are exact JSON integers. */

#define C_API_CV_FOLD_KFOLD (0)       /*!< \brief Standard K-Fold split. */
#define C_API_CV_FOLD_STRATIFIED (1)  /*!< \brief Stratified K-Fold split preserving class proportions. */
#define C_API_CV_FOLD_GROUP (2)       /*!< \brief Group K-Fold split keeping groups intact and balanced. */
#define C_API_ENSEMBLE_OVERRIDE_FREE      (0)  /*!< \brief Ensemble override parameter varies freely across members. */
#define C_API_ENSEMBLE_OVERRIDE_WORK      (1)  /*!< \brief Ensemble override parameter affects per-member compute work. */
#define C_API_ENSEMBLE_OVERRIDE_SHAPE     (2)  /*!< \brief Ensemble override parameter affects tree shape or iteration count. */
#define C_API_ENSEMBLE_OVERRIDE_IMMUTABLE (3)  /*!< \brief Ensemble override parameter is dataset/global-immutable. */
#if defined(_MSC_VER)
#  define FALCATA_DEPRECATED(msg) __declspec(deprecated(msg))  /*!< \brief Deprecated function. */
#elif defined(__GNUC__) || defined(__clang__)
#  define FALCATA_DEPRECATED(msg) __attribute__((deprecated(msg)))  /*!< \brief Deprecated function. */
#else
#  define FALCATA_DEPRECATED(msg)  /*!< \brief Deprecated function. */
#endif

/*!
 * \brief Get string message of the last error.
 * \return Error information
 */
FALCATA_C_EXPORT const char* FLC_GetLastError();

/*!
 * \brief Dump all parameter names with their aliases to JSON.
 * \param buffer_len String buffer length, if ``buffer_len < out_len``, you should re-allocate buffer
 * \param[out] out_len Actual output length
 * \param[out] out_str JSON format string of parameters, should pre-allocate memory
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DumpParamAliases(int64_t buffer_len,
                                            int64_t* out_len,
                                            char* out_str);

/*!
 * \brief Validate parameter keys when ``strict_params=true`` (no-op otherwise).
 *        Runs before dataset binning or accelerator allocation and ignores verbosity.
 * \param parameters Space-separated parameter string (``key=value``)
 * \return 0 when valid (or strict mode disabled), -1 when unknown parameters are found
 */
FALCATA_C_EXPORT int FLC_ValidateParameters(const char* parameters);

/*!
 * \brief Validate raw parameter keys (and optional values for hint context) when ``strict_flag != 0``.
 *        Avoids string tokenization so keys containing spaces, quotes, or ``=`` are never split.
 * \param num_keys Number of keys in ``keys``
 * \param keys Array of ``num_keys`` NUL-terminated raw key strings
 * \param values Optional array of ``num_keys`` NUL-terminated value strings (may be NULL)
 * \param strict_flag Non-zero to enforce strict unknown-key rejection
 * \return 0 when valid (or strict_flag == 0), -1 when unknown parameters are found
 */
FALCATA_C_EXPORT int FLC_ValidateParameterKeys(int32_t num_keys,
                                               const char* const* keys,
                                               const char* const* values,
                                               int32_t strict_flag);

/*!
 * \brief Register a callback function for log redirecting.
 * \param callback The callback function to register
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RegisterLogCallback(void (*callback)(const char*));

/*!
 * \brief Get number of samples based on parameters and total number of rows of data.
 * \param num_total_row Number of total rows
 * \param parameters Additional parameters, namely, ``bin_construct_sample_cnt`` is used to calculate returned value
 * \param[out] out Number of samples. This value is used to pre-allocate memory to hold sample indices when calling ``FLC_SampleIndices``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_GetSampleCount(int32_t num_total_row,
                                          const char* parameters,
                                          int* out);

/*!
 * \brief Create sample indices for total number of rows.
 * \note
 * You should pre-allocate memory for ``out``, you can get its length by ``FLC_GetSampleCount``.
 * \param num_total_row Number of total rows
 * \param parameters Additional parameters, namely, ``bin_construct_sample_cnt`` and ``data_random_seed`` are used to produce the output
 * \param[out] out Created indices, type is int32_t
 * \param[out] out_len Number of indices
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SampleIndices(int32_t num_total_row,
                                         const char* parameters,
                                         void* out,
                                         int32_t* out_len);

/*!
 * \brief Get a ByteBuffer value at an index.
 * \param handle Handle of byte buffer to be read
 * \param index Index of value to return
 * \param[out] out_val Byte value at index to return
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ByteBufferGetAt(ByteBufferHandle handle, int32_t index, uint8_t* out_val);

/*!
 * \brief Free space for byte buffer.
 * \param handle Handle of byte buffer to be freed
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ByteBufferFree(ByteBufferHandle handle);

/* --- start Dataset interface */

/*!
 * \brief Load dataset from file (like Falcata CLI version does).
 * \param filename The name of the file
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out A loaded dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromFile(const char* filename,
                                                 const char* parameters,
                                                 const DatasetHandle reference,
                                                 DatasetHandle* out);

/*!
 * \brief Allocate the space for dataset and bucket feature bins according to sampled data.
 * \param sample_data Sampled data, grouped by the column
 * \param sample_indices Indices of sampled data
 * \param ncol Number of columns
 * \param num_per_col Size of each sampling column
 * \param num_sample_row Number of sampled rows
 * \param num_local_row Total number of rows local to machine
 * \param num_dist_row Number of total distributed rows
 * \param parameters Additional parameters
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromSampledColumn(double** sample_data,
                                                          int** sample_indices,
                                                          int32_t ncol,
                                                          const int* num_per_col,
                                                          int32_t num_sample_row,
                                                          int32_t num_local_row,
                                                          int64_t num_dist_row,
                                                          const char* parameters,
                                                          DatasetHandle* out);

/*!
 * \brief Allocate the space for dataset and bucket feature bins according to reference dataset.
 * \param reference Used to align bin mapper with other dataset
 * \param num_total_row Number of total rows
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateByReference(const DatasetHandle reference,
                                                    int64_t num_total_row,
                                                    DatasetHandle* out);

/*!
 * \brief Allocate the space for dataset and bucket feature bins according to reference dataset,
 *        honoring explicit cuda_plan zerocopy_cols overrides in parameters (other parameters are ignored).
 * \param reference Used to align bin mapper with other dataset
 * \param num_total_row Number of total rows
 * \param parameters Additional parameters (may be nullptr or empty; only cuda_plan zerocopy_cols is applied)
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateByReferenceEx(const DatasetHandle reference,
                                                      int64_t num_total_row,
                                                      const char* parameters,
                                                      DatasetHandle* out);

/*!
 * \brief Initialize the Dataset for streaming.
 * \param dataset Handle of dataset
 * \param has_weights Whether the dataset has Metadata weights
 * \param has_init_scores Whether the dataset has Metadata initial scores
 * \param has_queries Whether the dataset has Metadata queries/groups
 * \param nclasses Number of initial score classes
 * \param nthreads Number of external threads that will use the PushRows APIs
 * \param omp_max_threads Maximum number of OpenMP threads (-1 for default)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetInitStreaming(DatasetHandle dataset,
                                                int32_t has_weights,
                                                int32_t has_init_scores,
                                                int32_t has_queries,
                                                int32_t nclasses,
                                                int32_t nthreads,
                                                int32_t omp_max_threads);

/*!
 * \brief Allocate the space for dataset and bucket feature bins according to serialized reference dataset.
 * \param ref_buffer A binary representation of the dataset schema (feature groups, bins, etc.)
 * \param ref_buffer_size The size of the reference array in bytes
 * \param num_row Number of total rows the dataset will contain
 * \param num_classes Number of classes (will be used only in case of multiclass and specifying initial scores)
 * \param parameters Additional parameters
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromSerializedReference(const void* ref_buffer,
                                                                int32_t ref_buffer_size,
                                                                int64_t num_row,
                                                                int32_t num_classes,
                                                                const char* parameters,
                                                                DatasetHandle* out);

/*!
 * \brief Push data to existing dataset, if ``nrow + start_row == num_total_row``, will call ``dataset->FinishLoad``.
 * \param dataset Handle of dataset
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param start_row Row start index
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetPushRows(DatasetHandle dataset,
                                           const void* data,
                                           int data_type,
                                           int32_t nrow,
                                           int32_t ncol,
                                           int32_t start_row);

/*!
 * \brief Push data to existing dataset.
 *        The general flow for a streaming scenario is:
 *        1. create Dataset "schema" (e.g. ``FLC_DatasetCreateFromSampledColumn``)
 *        2. init them for thread-safe streaming (``FLC_DatasetInitStreaming``)
 *        3. push data (``FLC_DatasetPushRowsWithMetadata`` or ``FLC_DatasetPushRowsByCSRWithMetadata``)
 *        4. call ``FLC_DatasetMarkFinished``
 * \param dataset Handle of dataset
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows
 * \param ncol Number of feature columns
 * \param start_row Row start index, i.e., the index at which to start inserting data
 * \param label Pointer to array with nrow labels
 * \param weight Optional pointer to array with nrow weights
 * \param init_score Optional pointer to array with nrow*nclasses initial scores, in column format
 * \param query Optional pointer to array with nrow query values
 * \param tid The id of the calling thread, from 0...N-1 threads
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetPushRowsWithMetadata(DatasetHandle dataset,
                                                       const void* data,
                                                       int data_type,
                                                       int32_t nrow,
                                                       int32_t ncol,
                                                       int32_t start_row,
                                                       const float* label,
                                                       const float* weight,
                                                       const double* init_score,
                                                       const int32_t* query,
                                                       int32_t tid);

/*!
 * \brief Push data to existing dataset, if ``nrow + start_row == num_total_row``, will call ``dataset->FinishLoad``.
 * \param dataset Handle of dataset
 * \param indptr Pointer to row headers
 * \param indptr_type Type of ``indptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nindptr Number of rows in the matrix + 1
 * \param nelem Number of nonzero elements in the matrix
 * \param num_col Number of columns
 * \param start_row Row start index
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetPushRowsByCSR(DatasetHandle dataset,
                                                const void* indptr,
                                                int indptr_type,
                                                const int32_t* indices,
                                                const void* data,
                                                int data_type,
                                                int64_t nindptr,
                                                int64_t nelem,
                                                int64_t num_col,
                                                int64_t start_row);

/*!
 * \brief Push CSR data to existing dataset. (See ``FLC_DatasetPushRowsWithMetadata`` for more details.)
 * \param dataset Handle of dataset
 * \param indptr Pointer to row headers
 * \param indptr_type Type of ``indptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nindptr Number of rows in the matrix + 1
 * \param nelem Number of nonzero elements in the matrix
 * \param start_row Row start index
 * \param label Pointer to array with nindptr-1 labels
 * \param weight Optional pointer to array with nindptr-1 weights
 * \param init_score Optional pointer to array with (nindptr-1)*nclasses initial scores, in column format
 * \param query Optional pointer to array with nindptr-1 query values
 * \param tid The id of the calling thread, from 0...N-1 threads
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetPushRowsByCSRWithMetadata(DatasetHandle dataset,
                                                            const void* indptr,
                                                            int indptr_type,
                                                            const int32_t* indices,
                                                            const void* data,
                                                            int data_type,
                                                            int64_t nindptr,
                                                            int64_t nelem,
                                                            int64_t start_row,
                                                            const float* label,
                                                            const float* weight,
                                                            const double* init_score,
                                                            const int32_t* query,
                                                            int32_t tid);

/*!
 * \brief Set whether or not the Dataset waits for a manual MarkFinished call or calls FinishLoad on itself automatically.
 *        Set to 1 for streaming scenario, and use ``FLC_DatasetMarkFinished`` to manually finish the Dataset.
 * \param dataset Handle of dataset
 * \param wait Whether to wait or not (1 or 0)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetSetWaitForManualFinish(DatasetHandle dataset, int wait);

/*!
 * \brief Mark the Dataset as complete by calling ``dataset->FinishLoad``.
 * \param dataset Handle of dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetMarkFinished(DatasetHandle dataset);

/*!
 * \brief Create a dataset from CSR format.
 * \param indptr Pointer to row headers
 * \param indptr_type Type of ``indptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nindptr Number of rows in the matrix + 1
 * \param nelem Number of nonzero elements in the matrix
 * \param num_col Number of columns
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromCSR(const void* indptr,
                                                int indptr_type,
                                                const int32_t* indices,
                                                const void* data,
                                                int data_type,
                                                int64_t nindptr,
                                                int64_t nelem,
                                                int64_t num_col,
                                                const char* parameters,
                                                const DatasetHandle reference,
                                                DatasetHandle* out);

/*!
 * \brief Create a dataset from CSR format through callbacks.
 * \param get_row_funptr Pointer to ``std::function<void(int idx, std::vector<std::pair<int, double>>& ret)>``
 *                       (called for every row and expected to clear and fill ``ret``)
 * \param num_rows Number of rows
 * \param num_col Number of columns
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromCSRFunc(void* get_row_funptr,
                                                    int num_rows,
                                                    int64_t num_col,
                                                    const char* parameters,
                                                    const DatasetHandle reference,
                                                    DatasetHandle* out);

/*!
 * \brief Create a dataset from CSC format.
 * \param col_ptr Pointer to column headers
 * \param col_ptr_type Type of ``col_ptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to row indices
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param ncol_ptr Number of columns in the matrix + 1
 * \param nelem Number of nonzero elements in the matrix
 * \param num_row Number of rows
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromCSC(const void* col_ptr,
                                                int col_ptr_type,
                                                const int32_t* indices,
                                                const void* data,
                                                int data_type,
                                                int64_t ncol_ptr,
                                                int64_t nelem,
                                                int64_t num_row,
                                                const char* parameters,
                                                const DatasetHandle reference,
                                                DatasetHandle* out);

/*!
 * \brief Create dataset from dense matrix.
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32``, ``C_API_DTYPE_FLOAT64``, ``C_API_DTYPE_INT8``, ``C_API_DTYPE_INT16``, ``C_API_DTYPE_UINT8``, ``C_API_DTYPE_UINT16`` or ``C_API_DTYPE_FLOAT16``
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param is_row_major 1 for row-major, 0 for column-major
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromMat(const void* data,
                                                int data_type,
                                                int32_t nrow,
                                                int32_t ncol,
                                                int is_row_major,
                                                const char* parameters,
                                                const DatasetHandle reference,
                                                DatasetHandle* out);

/*!
 * \brief Create dataset from a dense matrix that lives in CUDA device memory
 *        (e.g. a CuPy array or any ``__cuda_array_interface__`` producer).
 *        Requires a CUDA build and ``device_type=cuda``; bin boundaries are
 *        found from a sampled copy of the rows and the matrix is binned on
 *        the device without ever being fully materialized on the host.
 * \param data Device pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32``, ``C_API_DTYPE_FLOAT64``, ``C_API_DTYPE_INT8``, ``C_API_DTYPE_INT16``, ``C_API_DTYPE_UINT8``, ``C_API_DTYPE_UINT16`` or ``C_API_DTYPE_FLOAT16``
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param is_row_major 1 for row-major, 0 for column-major
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromMatDevice(const void* data,
                                                      int data_type,
                                                      int32_t nrow,
                                                      int32_t ncol,
                                                      int is_row_major,
                                                      const char* parameters,
                                                      const DatasetHandle reference,
                                                      DatasetHandle* out);

/*!
 * \brief Create dataset from array of dense matrices.
 * \param nmat Number of dense matrices
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32``, ``C_API_DTYPE_FLOAT64``, ``C_API_DTYPE_INT8``, ``C_API_DTYPE_INT16``, ``C_API_DTYPE_UINT8``, ``C_API_DTYPE_UINT16`` or ``C_API_DTYPE_FLOAT16``
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param is_row_major Pointer to the data layouts. 1 for row-major, 0 for column-major
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromMats(int32_t nmat,
                                                 const void** data,
                                                 int data_type,
                                                 int32_t* nrow,
                                                 int32_t ncol,
                                                 int* is_row_major,
                                                 const char* parameters,
                                                 const DatasetHandle reference,
                                                 DatasetHandle* out);

/*!
 * \brief Create dataset from an array of dense matrices that live in CUDA
 *        device memory: the device analogue of ``FLC_DatasetCreateFromMats``.
 *        Bin boundaries are found from one sample drawn across all chunks
 *        (identical to the sample the host path draws from the equal
 *        concatenated matrix) and every chunk is then binned on the device at
 *        its row offset. All chunks must be device-resident for the duration
 *        of the call; to stream chunks through a single reusable device
 *        buffer use the ``FLC_DatasetDeviceBuilder*`` functions instead.
 *        Requires a CUDA build and ``device_type=cuda``.
 * \param nmat Number of dense matrices
 * \param data Device pointers to the matrices
 * \param data_type Type of ``data`` pointers, can be ``C_API_DTYPE_FLOAT32``, ``C_API_DTYPE_FLOAT64``, ``C_API_DTYPE_INT8``, ``C_API_DTYPE_INT16``, ``C_API_DTYPE_UINT8``, ``C_API_DTYPE_UINT16`` or ``C_API_DTYPE_FLOAT16``
 * \param nrow Number of rows of each matrix
 * \param ncol Number of columns (shared by all matrices)
 * \param is_row_major Data layouts of each matrix. 1 for row-major, 0 for column-major
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromMatsDevice(int32_t nmat,
                                                       const void** data,
                                                       int data_type,
                                                       const int32_t* nrow,
                                                       int32_t ncol,
                                                       const int* is_row_major,
                                                       const char* parameters,
                                                       const DatasetHandle reference,
                                                       DatasetHandle* out);

/*!
 * \brief Begin a chunked (streaming) dataset build from dense matrix chunks,
 *        keeping peak device memory at one chunk plus the binned output
 *        instead of the whole raw matrix. Requires a CUDA build and
 *        ``device_type=cuda``.
 *
 *        Protocol (all row counts over all calls must sum to ``total_nrow``,
 *        chunks are consumed in ascending row order, any chunk sizes):
 *        1. without ``reference``: call ``FLC_DatasetDeviceBuilderSampleChunk``
 *           once per chunk (this only reads the rows selected for the bin
 *           boundary sample, so a host chunk costs no device upload); with a
 *           ``reference`` dataset skip this phase entirely.
 *        2. call ``FLC_DatasetDeviceBuilderPushChunk`` once per chunk to bin
 *           it. Each call is synchronous: when it returns the chunk buffer is
 *           no longer referenced and may be freed or reused for the next
 *           upload, so a caller with host data needs only one chunk-sized
 *           device buffer for the whole build.
 *        3. call ``FLC_DatasetDeviceBuilderFinish`` to obtain the dataset
 *           (this also frees the builder).
 *        Use ``FLC_DatasetDeviceBuilderFree`` to abandon a build on an error
 *        path.
 *
 *        A chunk passed with ``is_device_ptr=0`` may live in host memory; it
 *        is streamed through a pinned staging ring. The declared
 *        ``missing_sentinel`` dataset parameter is honored (integer/float16
 *        data types only).
 * \param total_nrow Total number of rows over all chunks (int32 suffices: Dataset rows are
 *        ``data_size_t``, i.e. int32, so no dataset exceeds INT32_MAX rows)
 * \param ncol Number of columns
 * \param data_type Type of the chunk pointers, can be ``C_API_DTYPE_FLOAT32``, ``C_API_DTYPE_FLOAT64``, ``C_API_DTYPE_INT8``, ``C_API_DTYPE_INT16``, ``C_API_DTYPE_UINT8``, ``C_API_DTYPE_UINT16`` or ``C_API_DTYPE_FLOAT16``
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out Created builder
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetDeviceBuilderCreate(int32_t total_nrow,
                                                      int32_t ncol,
                                                      int data_type,
                                                      const char* parameters,
                                                      const DatasetHandle reference,
                                                      DatasetBuilderHandle* out);

/*!
 * \brief Feed one chunk to the bin-boundary sampling phase of a device
 *        dataset builder created without a reference. Only the sampled rows
 *        are read (and copied to the host); the chunk buffer may be freed or
 *        reused as soon as the call returns.
 * \param handle Builder handle
 * \param data Pointer to the chunk's values
 * \param nrow Number of rows in the chunk
 * \param is_row_major 1 for row-major data, 0 for column-major
 * \param is_device_ptr 1 when ``data`` is a CUDA device pointer, 0 for host memory
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetDeviceBuilderSampleChunk(DatasetBuilderHandle handle,
                                                           const void* data,
                                                           int32_t nrow,
                                                           int is_row_major,
                                                           int is_device_ptr);

/*!
 * \brief Bin one chunk of rows into the dataset being built. The first call
 *        constructs the bin mappers (from the completed sampling phase or the
 *        reference dataset). Synchronous: the chunk buffer may be freed or
 *        reused as soon as the call returns.
 * \param handle Builder handle
 * \param data Pointer to the chunk's values
 * \param nrow Number of rows in the chunk
 * \param is_row_major 1 for row-major data, 0 for column-major
 * \param is_device_ptr 1 when ``data`` is a CUDA device pointer, 0 for host memory
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetDeviceBuilderPushChunk(DatasetBuilderHandle handle,
                                                         const void* data,
                                                         int32_t nrow,
                                                         int is_row_major,
                                                         int is_device_ptr);

/*!
 * \brief Finish a chunked device dataset build after every row has been
 *        pushed. On success the builder is freed and must not be used again.
 * \param handle Builder handle
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetDeviceBuilderFinish(DatasetBuilderHandle handle,
                                                      DatasetHandle* out);

/*!
 * \brief Free a device dataset builder without finishing it (error paths).
 * \param handle Builder handle
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetDeviceBuilderFree(DatasetBuilderHandle handle);

/*!
 * \brief Create dataset from Arrow.
 * \deprecated This function is deprecated in favor of ``FLC_DatasetCreateFromArrowStream``.
 * \param n_chunks The number of Arrow arrays passed to this function
 * \param chunks Pointer to the list of Arrow arrays
 * \param schema Pointer to the schema of all Arrow arrays
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT FALCATA_DEPRECATED("Use FLC_DatasetCreateFromArrowStream instead.")
int FLC_DatasetCreateFromArrow(int64_t n_chunks,
                                                  struct ArrowArray* chunks,
                                                  struct ArrowSchema* schema,
                                                  const char* parameters,
                                                  const DatasetHandle reference,
                                                  DatasetHandle *out);

/*!
 * \brief Create dataset from Arrow stream.
 * \param stream Arrow stream pointer
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromArrowStream(struct ArrowArrayStream* stream,
                                                        const char* parameters,
                                                        const DatasetHandle reference,
                                                        DatasetHandle *out);

/*!
 * \brief Create dataset directly from per-column typed host buffers (e.g. mixed-dtype / categorical pandas DataFrames).
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param col_data Array of ``ncol`` pointers to each column's element buffer
 * \param col_na_mask Optional array of ``ncol`` pointers to contiguous 1-byte NA masks (nonzero = missing/NaN);
 *                    the outer array or any individual entry may be nullptr
 * \param col_dtypes Array of ``ncol`` ``C_API_DTYPE_*`` codes (all numeric, float16 and bool types supported)
 * \param col_strides Optional array of ``ncol`` signed byte strides between consecutive rows; nullptr means contiguous
 * \param col_flags Optional array of ``ncol`` ``C_API_COLUMN_FLAG_*`` bitmasks; nullptr means all zero
 * \param parameters Additional parameters
 * \param reference Used to align bin mapper with other dataset, nullptr means isn't used
 * \param[out] out Created dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromColumnArrays(int32_t nrow,
                                                       int32_t ncol,
                                                       const void* const* col_data,
                                                       const uint8_t* const* col_na_mask,
                                                       const int* col_dtypes,
                                                       const int64_t* col_strides,
                                                       const int* col_flags,
                                                       const char* parameters,
                                                       const DatasetHandle reference,
                                                       DatasetHandle* out);

/*!
 * \brief Create subset of a data.
 * \param handle Handle of full dataset
 * \param used_row_indices Indices used in subset
 * \param num_used_row_indices Length of ``used_row_indices``
 * \param parameters Additional parameters
 * \param[out] out Subset of data
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetGetSubset(const DatasetHandle handle,
                                            const int32_t* used_row_indices,
                                            int32_t num_used_row_indices,
                                            const char* parameters,
                                            DatasetHandle* out);

/*!
 * \brief Save feature names to dataset.
 * \param handle Handle of dataset
 * \param feature_names Feature names
 * \param num_feature_names Number of feature names
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetSetFeatureNames(DatasetHandle handle,
                                                  const char** feature_names,
                                                  int num_feature_names);

/*!
 * \brief Get feature names of dataset.
 * \param handle Handle of dataset
 * \param len Number of ``char*`` pointers stored at ``out_strs``.
 *            If smaller than the max size, only this many strings are copied
 * \param[out] num_feature_names Number of feature names
 * \param buffer_len Size of pre-allocated strings.
 *                   Content is copied up to ``buffer_len - 1`` and null-terminated
 * \param[out] out_buffer_len String sizes required to do the full string copies
 * \param[out] feature_names Feature names, should pre-allocate memory
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetGetFeatureNames(DatasetHandle handle,
                                                  const int len,
                                                  int* num_feature_names,
                                                  const size_t buffer_len,
                                                  size_t* out_buffer_len,
                                                  char** feature_names);

/*!
 * \brief Free space for dataset.
 * \param handle Handle of dataset to be freed
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetFree(DatasetHandle handle);

/*!
 * \brief Release a dataset's device columns, keeping the host side usable.
 *        They upload again on the next device use. A no-op on a CPU
 *        dataset, or one whose columns are not resident.
 *
 *        Not safe while a booster is training on this dataset: the CUDA
 *        tree learner caches a raw pointer to the columns, and the next
 *        device use builds a new set rather than refilling the old one.
 * \param handle Handle of dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetFreeDeviceData(DatasetHandle handle);

/*!
 * \brief Save dataset to binary file.
 * \param handle Handle of dataset
 * \param filename The name of the file
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetSaveBinary(DatasetHandle handle,
                                             const char* filename);

/*!
 * \brief Create a dataset schema representation as a binary byte array (excluding data).
 * \param handle Handle of dataset
 * \param[out] out The output byte array
 * \param[out] out_len The length of the output byte array (returned for convenience)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetSerializeReferenceToBinary(DatasetHandle handle,
                                                             ByteBufferHandle* out,
                                                             int32_t* out_len);

/*!
 * \brief Save dataset to text file, intended for debugging use only.
 * \param handle Handle of dataset
 * \param filename The name of the file
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetDumpText(DatasetHandle handle,
                                           const char* filename);

/*!
 * \brief Set vector to a content in info.
 * \note
 * - \a group, \a position, \a era and \a constraint_group only work for ``C_API_DTYPE_INT32``;
 * - \a label, \a label_upper_bound and \a weight only work for ``C_API_DTYPE_FLOAT32``;
 * - \a init_score only works for ``C_API_DTYPE_FLOAT64``.
 * Passing ``field_data == NULL`` or ``num_element == 0`` for \a label_upper_bound, \a era or \a constraint_group clears any previously set values.
 * \param handle Handle of dataset
 * \param field_name Field name, can be \a label, \a label_upper_bound, \a weight, \a init_score, \a group, \a position, \a era, \a constraint_group
 * \param field_data Pointer to data vector
 * \param num_element Number of elements in ``field_data``
 * \param type Type of ``field_data`` pointer, can be ``C_API_DTYPE_INT32``, ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetSetField(DatasetHandle handle,
                                           const char* field_name,
                                           const void* field_data,
                                           int num_element,
                                           int type);

/*!
 * \brief Set vector to a content in info.
 * \deprecated This function is deprecated in favor of ``FLC_DatasetSetFieldFromArrowStream``.
 * \note
 * - \a group converts input datatype into ``int32``;
 * - \a label and \a weight convert input datatype into ``float32``;
 * - \a init_score converts input datatype into ``float64``.
 * \param handle Handle of dataset
 * \param field_name Field name, can be \a label, \a weight, \a init_score, \a group
 * \param n_chunks The number of Arrow arrays passed to this function
 * \param chunks Pointer to the list of Arrow arrays
 * \param schema Pointer to the schema of all Arrow arrays
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT FALCATA_DEPRECATED("Use FLC_DatasetSetFieldFromArrowStream instead.")
int FLC_DatasetSetFieldFromArrow(DatasetHandle handle,
                                                    const char* field_name,
                                                    int64_t n_chunks,
                                                    struct ArrowArray* chunks,
                                                    struct ArrowSchema* schema);

/*!
 * \brief Set vector to a content in info.
 * \note
 * - \a group converts input datatype into ``int32``;
 * - \a label and \a weight convert input datatype into ``float32``;
 * - \a init_score converts input datatype into ``float64``.
 * \param handle Handle of dataset
 * \param field_name Field name, can be \a label, \a weight, \a init_score, \a group
 * \param stream Arrow stream pointer
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetSetFieldFromArrowStream(DatasetHandle handle,
                                                          const char* field_name,
                                                          struct ArrowArrayStream* stream);

/*!
 * \brief Get info vector from dataset.
 * \param handle Handle of dataset
 * \param field_name Field name, can be \a label, \a label_matrix, \a label_upper_bound, \a weight, \a init_score, \a group, \a position, \a era, \a constraint_group.
 *        \a label has one value per row (the first target of a multi-target label). \a label_matrix has every target, column-major, with NaN for missing labels
 * \param[out] out_len Used to set result length
 * \param[out] out_ptr Pointer to the result
 * \param[out] out_type Type of result pointer, can be ``C_API_DTYPE_INT32``, ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetGetField(DatasetHandle handle,
                                           const char* field_name,
                                           int* out_len,
                                           const void** out_ptr,
                                           int* out_type);

/*!
 * \brief Raise errors for attempts to update dataset parameters.
 * \param old_parameters Current dataset parameters
 * \param new_parameters New dataset parameters
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetUpdateParamChecking(const char* old_parameters,
                                                      const char* new_parameters);

/*!
 * \brief Get number of data points.
 * \param handle Handle of dataset
 * \param[out] out The address to hold number of data points
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetGetNumData(DatasetHandle handle,
                                             int* out);

/*!
 * \brief Get number of features.
 * \param handle Handle of dataset
 * \param[out] out The address to hold number of features
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetGetNumFeature(DatasetHandle handle,
                                                int* out);

/*!
 * \brief Get number of bins for feature.
 * \param handle Handle of dataset
 * \param feature Index of the feature
 * \param[out] out The address to hold number of bins
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetGetFeatureNumBin(DatasetHandle handle,
                                                   int feature,
                                                   int* out);

/*!
 * \brief Add features from ``source`` to ``target``.
 * \param target The handle of the dataset to add features to
 * \param source The handle of the dataset to take features from
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_DatasetAddFeaturesFrom(DatasetHandle target,
                                                  DatasetHandle source);

/* --- start Booster interfaces */

/*!
* \brief Get int representing whether booster is fitting linear trees.
* \param handle Handle of booster
* \param[out] out The address to hold linear trees indicator
* \return 0 when succeed, -1 when failure happens
*/
FALCATA_C_EXPORT int FLC_BoosterGetLinear(BoosterHandle handle, int* out);

/*!
* \brief Get int representing whether booster averages its trees' outputs (e.g. a random forest).
* \param handle Handle of booster
* \param[out] out The address to hold 1 if outputs are averaged across iterations, else 0
* \return 0 when succeed, -1 when failure happens
*/
FALCATA_C_EXPORT int FLC_BoosterGetAverageOutput(BoosterHandle handle, int* out);

/*!
* \brief Normalize raw scores produced by ``handle`` into starting margins suitable for ``Dataset`` ``init_score``
*        when continuing training with a summing booster (such as ``gbdt`` or ``dart``). For an averaged random forest
*        with ``N > 1`` iterations, divides ``scores[0..num_scores)`` by ``N`` in place; no-op otherwise.
* \param handle Handle of the initial booster that produced ``scores`` via raw-score prediction
* \param scores In-out array of raw scores to normalize in place
* \param num_scores Number of elements in ``scores``
* \return 0 when succeed, -1 when failure happens
*/
FALCATA_C_EXPORT int FLC_BoosterNormalizeInitScore(BoosterHandle handle,
                                                   double* scores,
                                                   int64_t num_scores);

/*!
* \brief Get the number of values stored per leaf; > 1 marks a vector-leaf model.
* \param handle Handle of booster
* \param[out] out The address to hold the leaf value dimension
* \return 0 when succeed, -1 when failure happens
*/
FALCATA_C_EXPORT int FLC_BoosterGetLeafValueDim(BoosterHandle handle, int* out);

/*!
* \brief Get whether the raw outputs are class shares, as in a random forest with ``objective=multiclass``.
*        Its prediction normalizes them. Other multiclass models have margins and use the softmax.
* \param handle Handle of booster
* \param[out] out The address to hold 1 for class shares, else 0
* \return 0 when succeed, -1 when failure happens
*/
FALCATA_C_EXPORT int FLC_BoosterOutputsClassShares(BoosterHandle handle, int* out);

/*!
* \brief Apply the booster's objective inverse-link output conversion to raw margin scores.
* \param handle Handle of booster
* \param num_rows Number of rows in raw_scores
* \param raw_scores Input row-major raw margin scores (length num_rows * num_class)
* \param[out] out_scores Output row-major converted predictions (may alias raw_scores)
* \return 0 when succeed, -1 when failure happens
*/
FALCATA_C_EXPORT int FLC_BoosterConvertOutput(BoosterHandle handle,
                                              int64_t num_rows,
                                              const double* raw_scores,
                                              double* out_scores);

/*!
* \brief Add a prediction offset once to the scores of a booster and convert them to predictions.
* \note
* The offset is added to the margin that the objective converts. For a random forest that is the average of its trees,
* while its raw scores are their sum. With an offset of 0 the result is the normal prediction.
* With from_prediction the scores are predictions on the target scale, such as a weighted blend of boosters with this
* booster's objective: they are converted back to the margin first. That needs one output per row and an identity,
* exponential, signed square, sigmoid or softplus conversion. Where the link does not reach negative values,
* their magnitude is moved; blended probabilities outside [0, 1] are limited to it. An offset of 0 changes nothing.
* \param handle Handle of booster
* \param scores Row-major raw scores, or predictions if from_prediction is 1 (length num_rows * outputs per row)
* \param num_rows Number of rows in scores
* \param from_prediction 1 if scores are predictions, 0 if they are raw scores
* \param offset Offsets on the link scale, or exposures; finite, added to every output of a row
* \param num_offset Length of offset: 1 (one value for all rows) or num_rows
* \param is_exposure 1 if offset holds positive exposures whose logarithm is the offset, 0 otherwise
* \param raw_score 1 to return the raw scores plus the offset, 0 to return predictions
* \param start_iteration Start iteration that raw scores were predicted with
* \param num_iteration Number of iterations that raw scores were predicted with, <= 0 means all
* \param data_on_device 1 if scores, offset and out_scores are CUDA device pointers on one device, 0 for host memory
* \param stream CUDA stream (cudaStream_t) that the device arrays were written on; ignored for host memory
* \param deterministic 1 to use the CPU's math functions for device arrays, as FLC_BoosterPredictForMatCUDA does
* \param[out] out_scores Row-major result, same length and memory as scores (may alias scores)
* \return 0 when succeed, -1 when failure happens
*/
FALCATA_C_EXPORT int FLC_BoosterApplyOffset(BoosterHandle handle,
                                             const double* scores,
                                             int64_t num_rows,
                                             int from_prediction,
                                             const double* offset,
                                             int64_t num_offset,
                                             int is_exposure,
                                             int raw_score,
                                             int start_iteration,
                                             int num_iteration,
                                             int data_on_device,
                                             void* stream,
                                             int deterministic,
                                             double* out_scores);

/*!
* \brief Check whether the booster's objective applies a non-identity output transform.
* \param handle Handle of booster
* \param[out] out_has_transform Set to 1 if ConvertOutput is non-identity (e.g. exp, sigmoid, reg_sqrt), 0 otherwise
* \return 0 when succeed, -1 when failure happens
*/
FALCATA_C_EXPORT int FLC_BoosterHasOutputTransform(BoosterHandle handle,
                                                   int* out_has_transform);

/*!
 * \brief Create a new boosting learner.
 * \param train_data Training dataset
 * \param parameters Parameters in format 'key1=value1 key2=value2'
 * \param[out] out Handle of created booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreate(const DatasetHandle train_data,
                                         const char* parameters,
                                         BoosterHandle* out);

/*!
 * \brief Create a new boosting learner that continues training from a model.
 *
 * Like ``FLC_BoosterCreate`` followed by ``FLC_BoosterMerge``, except that with ``objective=ordinal_cdf`` and no
 * ``ordinal_thresholds`` in ``parameters`` the thresholds of ``init_model`` are used instead of being chosen from the
 * new labels. The caller sets the starting margins of ``init_model`` as the ``init_score`` of ``train_data`` (raw
 * scores for summed models, or raw scores divided by the number of iterations for an averaged random forest when
 * continuing with a summing boosting type such as ``gbdt`` or ``dart``).
 * \param train_data Training dataset
 * \param init_model Booster to continue from. It is not changed
 * \param parameters Parameters in format 'key1=value1 key2=value2'
 * \param[out] out Handle of created booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreateContinued(const DatasetHandle train_data,
                                                const BoosterHandle init_model,
                                                const char* parameters,
                                                BoosterHandle* out);

/*!
 * \brief Load an existing booster from model file.
 * \param filename Filename of model
 * \param[out] out_num_iterations Number of iterations of this booster
 * \param[out] out Handle of created booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreateFromModelfile(const char* filename,
                                                      int* out_num_iterations,
                                                      BoosterHandle* out);

/*!
 * \brief Load an existing booster from string.
 * \param model_str Model string
 * \param[out] out_num_iterations Number of iterations of this booster
 * \param[out] out Handle of created booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterLoadModelFromString(const char* model_str,
                                                      int* out_num_iterations,
                                                      BoosterHandle* out);

/*!
 * \brief Deep-copy an existing booster in memory, detached from any training or validation datasets.
 * \param handle Handle of source booster
 * \param start_iteration Start index of the iteration that should be copied
 * \param num_iteration Number of iterations to copy; ``<= 0`` means all remaining iterations
 * \param[out] out Handle of cloned booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterClone(BoosterHandle handle,
                                      int start_iteration,
                                      int num_iteration,
                                      BoosterHandle* out);

/*!
 * \brief Get parameters as JSON string.
 * \param handle Handle of booster
 * \param buffer_len Allocated space for string
 * \param[out] out_len Actual size of string
 * \param[out] out_str JSON string containing parameters
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetLoadedParam(BoosterHandle handle,
                                                 int64_t buffer_len,
                                                 int64_t* out_len,
                                                 char* out_str);


/*!
 * \brief Free space for booster.
 * \param handle Handle of booster to be freed
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterFree(BoosterHandle handle);

/*!
 * \brief Shuffle models.
 * \param handle Handle of booster
 * \param start_iter The first iteration that will be shuffled
 * \param end_iter The last iteration that will be shuffled
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterShuffleModels(BoosterHandle handle,
                                                int start_iter,
                                                int end_iter);

/*!
 * \brief Merge model from ``other_handle`` into ``handle``.
 * \param handle Handle of booster, will merge another booster into this one
 * \param other_handle Other handle of booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterMerge(BoosterHandle handle,
                                        BoosterHandle other_handle);

/*!
 * \brief Add new validation data to booster.
 * \param handle Handle of booster
 * \param valid_data Validation dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterAddValidData(BoosterHandle handle,
                                               const DatasetHandle valid_data);

/*!
 * \brief Reset training data for booster.
 * \param handle Handle of booster
 * \param train_data Training dataset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterResetTrainingData(BoosterHandle handle,
                                                    const DatasetHandle train_data);

/*!
 * \brief Reset config for booster.
 * \param handle Handle of booster
 * \param parameters Parameters in format 'key1=value1 key2=value2'
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterResetParameter(BoosterHandle handle,
                                                 const char* parameters);

/*!
 * \brief Set a unified 1-byte-per-row sample multiplicity vector ``row_mult[0..num_data-1]``
 *        on a Booster (0 = excluded, 1 = active 1x, 2..255 = integer multiplicity).
 *        Pass ``row_mult == NULL`` to clear.
 * \param handle Handle of booster
 * \param row_mult Array of ``num_data`` uint8 multiplicities, or NULL to clear
 * \param num_data Number of rows (must match training dataset rows when ``row_mult != NULL``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterSetRowMult(BoosterHandle handle,
                                           const uint8_t* row_mult,
                                           int32_t num_data);

/*!
 * \brief Get number of classes.
 * \param handle Handle of booster
 * \param[out] out_len Number of classes
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetNumClasses(BoosterHandle handle,
                                                int* out_len);

/*!
 * \brief Update the model for one iteration.
 * \param handle Handle of booster
 * \param[out] produced_empty_tree 1 means the tree(s) produced by this iteration did not have any splits.
 *                         This usually means that training is "finished" (calling this function again will not change the model's predictions).
 *                         However, that is not always the case.
 *                         For example, if you have added any randomness (like column sampling by setting ``feature_fraction_bynode < 1.0``),
 *                         it is possible that another call to this function would produce a non-empty tree.
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterUpdateOneIter(BoosterHandle handle,
                                                int* produced_empty_tree);

/*!
 * \brief Update the model for multiple iterations.
 * \param handle Handle of booster
 * \param num_iters Number of iterations to run (must be >= 0)
 * \param stop_on_empty_tree If non-zero, stop immediately when an iteration produces an empty tree
 *                           (i.e. ``FLC_BoosterUpdateOneIter`` would set ``produced_empty_tree`` to 1).
 *                           If 0, run all ``num_iters`` iterations even when empty trees occur.
 *                           With ``oob_early_stopping_window`` > 0, training also ends once every output has stopped, whatever this is
 * \param[out] out_completed_iters Number of iterations actually executed, 0 when every output had stopped before the call (see ``FLC_BoosterGetOOBStopIterations``) (may be NULL; updated with partial progress on failure)
 * \param[out] out_produced_empty_tree 1 if the last executed iteration produced an empty tree, 0 otherwise, also when no iteration was executed (may be NULL; updated on failure)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterUpdateManyIters(BoosterHandle handle,
                                                int num_iters,
                                                int stop_on_empty_tree,
                                                int* out_completed_iters,
                                                int* out_produced_empty_tree);

/*!
 * \brief Update the model for multiple iterations with optional built-in metric evaluation
 *        and early stopping inside C++.
 * \param handle Handle of booster
 * \param num_iters Number of iterations to run in this call (must be >= 0)
 * \param init_iteration Global 0-based starting iteration index of the training run (for ``min_iterations``)
 * \param start_step 0-based step offset of this call within ``total_iters`` (must be >= 0)
 * \param total_iters Total planned steps in the training run (must be >= ``start_step + num_iters``)
 * \param eval_freq Evaluate every ``eval_freq`` steps and on ``total_iters - 1`` (must be >= 1)
 * \param num_eval_datasets Number of dataset indices in ``eval_data_indices`` (must be >= 0)
 * \param eval_data_indices Array of dataset indices to evaluate in order (0 = train, 1+ = valid_sets), length ``num_eval_datasets``
 * \param stopping_rounds Early stopping patience in evaluations; <= 0 disables early stopping
 * \param min_iterations Minimum 1-based iteration count before early stopping records or counts (must be >= 0)
 * \param early_stop_active Per-slot flags (1 = active, 0 = ignored), length ``num_eval_datasets * num_metrics`` (may be NULL if ``stopping_rounds <= 0``)
 * \param higher_better Per-slot flags (1 = higher is better, 0 = lower is better), length ``num_eval_datasets * num_metrics`` (may be NULL if ``stopping_rounds <= 0``)
 * \param min_delta Per-slot minimum improvement delta, length ``num_eval_datasets * num_metrics`` (may be NULL if ``stopping_rounds <= 0``)
 * \param[in,out] es_has_best 0 before first post-warmup evaluation, 1 after full slot update, 2 if stopped during first post-warmup slot update (may be NULL if ``stopping_rounds <= 0``)
 * \param[in,out] es_best_score Per-slot best score, length ``num_slots`` (may be NULL if ``stopping_rounds <= 0``)
 * \param[in,out] es_best_iter Per-slot best 0-based global iteration, length ``num_slots`` (may be NULL if ``stopping_rounds <= 0``)
 * \param[in,out] es_evals_since_best Per-slot evaluations since best, length ``num_slots`` (may be NULL if ``stopping_rounds <= 0``)
 * \param[in,out] es_best_score_rows Row-major ``num_slots x num_slots`` array storing the full eval vector at ``es_best_iter[slot]`` (may be NULL if ``stopping_rounds <= 0``)
 * \param[out] out_completed_iters Number of iterations actually executed (may be NULL; updated with partial progress on failure)
 * \param[out] out_num_evals Number of evaluations actually performed (may be NULL; updated with partial progress on failure)
 *                           When ``oob_early_stopping_window`` ends training between two scheduled evaluations, the last
 *                           iteration is evaluated too: into ``out_last_eval_results`` only, and not counted here
 * \param[out] out_stop_reason 0 = completed ``num_iters``, 1 = early stopped, 2 = final iteration check, 3 = ``oob_early_stopping_window`` stopped every output (that iteration is the final one: 1 or 2 when early stopping is active too) (may be NULL)
 * \param[out] out_winning_slot Winning slot index when ``out_stop_reason`` is 1 or 2, else -1 (may be NULL)
 * \param[out] out_eval_results Optional row-major buffer receiving every evaluation (may be NULL). When non-NULL,
 *                              must have capacity for at least ``E * num_eval_datasets * num_metrics`` doubles,
 *                              where ``E`` is the number of evaluation steps ``s`` in ``[start_step, start_step + num_iters)``
 *                              satisfying ``eval_freq == 1 || (s + 1) % eval_freq == 0 || s == total_iters - 1``.
 * \param[out] out_last_eval_results Optional buffer of size ``num_slots`` receiving the last evaluation performed (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterUpdateManyItersWithEval(
    BoosterHandle handle,
    int num_iters,
    int init_iteration,
    int start_step,
    int total_iters,
    int eval_freq,
    int num_eval_datasets,
    const int* eval_data_indices,
    int stopping_rounds,
    int min_iterations,
    const int8_t* early_stop_active,
    const int8_t* higher_better,
    const double* min_delta,
    int* es_has_best,
    double* es_best_score,
    int* es_best_iter,
    int* es_evals_since_best,
    double* es_best_score_rows,
    int* out_completed_iters,
    int* out_num_evals,
    int* out_stop_reason,
    int* out_winning_slot,
    double* out_eval_results,
    double* out_last_eval_results);

/*!
 * \brief Update multiple cross-validation fold boosters for up to ``num_iters`` iterations,
 *        computing cross-fold mean and population standard deviation (ddof=0) of built-in
 *        evaluation metrics and optional early stopping inside C++.
 * \param handles Array of ``num_folds`` distinct non-NULL booster handles
 * \param num_folds Number of cross-validation folds (must be > 0)
 * \param num_iters Maximum number of iterations to execute in this call (must be >= 0)
 * \param init_iteration Starting iteration index for early-stopping ``min_iterations`` and ``es_best_iter`` (must be >= 0)
 * \param start_step 0-based step offset within the overall run of length ``total_iters`` (must be >= 0)
 * \param total_iters Total planned iterations in the overall run (must satisfy ``start_step + num_iters <= total_iters``)
 * \param eval_freq Evaluate every ``eval_freq`` steps and on the final step ``total_iters - 1`` (must be >= 1)
 * \param num_eval_datasets Number of dataset indices in ``eval_data_indices`` (may be 0)
 * \param eval_data_indices Dataset indices (0 = train, 1.. = valid) to evaluate on each fold in order
 * \param stopping_rounds Early-stopping patience in evaluations (<= 0 disables early stopping)
 * \param min_iterations Minimum 1-based iteration count before early stopping records or triggers (must be >= 0)
 * \param early_stop_active Per-slot flags (1 = active, 0 = ignored), length ``num_eval_datasets * num_metrics`` (may be NULL if ``stopping_rounds <= 0``)
 * \param higher_better Per-slot flags (1 = higher is better, 0 = lower is better), length ``num_eval_datasets * num_metrics`` (may be NULL if ``stopping_rounds <= 0``)
 * \param min_delta Per-slot minimum improvement delta, length ``num_eval_datasets * num_metrics`` (may be NULL if ``stopping_rounds <= 0``)
 * \param[in,out] es_has_best 0 before first post-warmup evaluation, 1 after full slot update, 2 if stopped during first post-warmup slot update (may be NULL if ``stopping_rounds <= 0``)
 * \param[in,out] es_best_score Per-slot best mean score, length ``num_slots`` (may be NULL if ``stopping_rounds <= 0``)
 * \param[in,out] es_best_iter Per-slot best 0-based global iteration, length ``num_slots`` (may be NULL if ``stopping_rounds <= 0``)
 * \param[in,out] es_evals_since_best Per-slot evaluations since best, length ``num_slots`` (may be NULL if ``stopping_rounds <= 0``)
 * \param[in,out] es_best_mean_rows Optional row-major ``num_slots x num_slots`` array storing the full mean eval vector at ``es_best_iter[slot]`` (may be NULL)
 * \param[in,out] es_best_std_rows Optional row-major ``num_slots x num_slots`` array storing the full stdv eval vector at ``es_best_iter[slot]`` (may be NULL)
 * \param[out] out_completed_iters Number of full cross-fold iterations actually executed (may be NULL; updated with partial progress on failure)
 * \param[out] out_num_evals Number of cross-fold evaluations actually performed (may be NULL; updated with partial progress on failure)
 *                           An iteration that ``oob_early_stopping_window`` makes the last one between two scheduled
 *                           evaluations goes into ``out_last_eval_results`` only, and is not counted here
 * \param[out] out_stop_reason 0 = completed ``num_iters``, 1 = early stopped, 2 = final iteration check, 3 = ``oob_early_stopping_window`` stopped every output (that iteration is the final one: 1 or 2 when early stopping is active too) (may be NULL)
 * \param[out] out_winning_slot Winning slot index when ``out_stop_reason`` is 1 or 2, else -1 (may be NULL)
 * \param[out] out_eval_means Optional row-major buffer receiving cross-fold mean metrics for every evaluation (may be NULL). When non-NULL,
 *                            must have capacity for at least ``E * num_eval_datasets * num_metrics`` doubles,
 *                            where ``E`` is the number of evaluation steps ``s`` in ``[start_step, start_step + num_iters)``
 *                            satisfying ``eval_freq == 1 || (s + 1) % eval_freq == 0 || s == total_iters - 1``.
 * \param[out] out_eval_stds Optional row-major buffer receiving cross-fold stdv (ddof=0) metrics for every evaluation (may be NULL). When non-NULL,
 *                           must have capacity for at least ``E * num_eval_datasets * num_metrics`` doubles.
 * \param[out] out_last_eval_means Optional buffer of size ``num_slots`` receiving the last cross-fold mean evaluation (may be NULL)
 * \param[out] out_last_eval_stds Optional buffer of size ``num_slots`` receiving the last cross-fold stdv evaluation (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CVBoostersUpdateManyItersWithEval(
    const BoosterHandle* handles,
    int num_folds,
    int num_iters,
    int init_iteration,
    int start_step,
    int total_iters,
    int eval_freq,
    int num_eval_datasets,
    const int* eval_data_indices,
    int stopping_rounds,
    int min_iterations,
    const int8_t* early_stop_active,
    const int8_t* higher_better,
    const double* min_delta,
    int* es_has_best,
    double* es_best_score,
    int* es_best_iter,
    int* es_evals_since_best,
    double* es_best_mean_rows,
    double* es_best_std_rows,
    int* out_completed_iters,
    int* out_num_evals,
    int* out_stop_reason,
    int* out_winning_slot,
    double* out_eval_means,
    double* out_eval_stds,
    double* out_last_eval_means,
    double* out_last_eval_stds);

/*!
 * \brief Train K independent GBDT chains (ensemble or all-folds-at-once CV) concurrently on one GPU
 *        sharing one immutable Dataset and unified uint8 row_mult sample multiplicities.
 * \param train_data Handle of training Dataset
 * \param base_parameters Shared base parameters string
 * \param num_members Number of ensemble members K (>= 1)
 * \param member_param_overrides Array of K per-member override parameter strings (nullable)
 * \param member_row_policies Array of K RowMultPolicy codes (0=all, 1=subsample, 2=bootstrap,
 *        3=fold_mask, 4=balanced_rus, 5=balanced_ros; nullable => all)
 * \param member_fold_ids Array of K holdout fold indices (-1 = none; nullable). A member with a fold index
 *        is a CV member whatever its row policy: policy 3 trains on all non-held-out rows, and any other
 *        policy is applied to the member's training rows only (held-out rows stay unresampled for
 *        validation and OOF; RUS/ROS class counts exclude the held-out fold)
 * \param member_row_params Array of K floats/doubles: subsample fraction or RUS/ROS target ratio
 *        (<= 0 = auto, resolved from the member's own training rows; nullable)
 * \param member_row_stochastic Array of K ints: non-zero for stochastic Poisson ROS (nullable => 1)
 * \param member_seeds Array of K uint32 seeds for Philox row_mult generation (nullable)
 * \param member_max_iterations Array of K per-member max rounds (<=0 uses num_iterations; nullable)
 * \param fold_ids Optional uint8 array of length num_data assigning each row to a CV fold (nullable)
 * \param base_row_mult Optional uint8 array of length num_data composed into every member's row_mult
 *        (e.g. Tomek Links keep mask from FLC_FindTomekLinks; nullable)
 * \param shared_feature_sampling Non-zero to share feature_fraction mask across members per iteration
 * \param num_iterations Global maximum boosting iterations
 * \param early_stopping_rounds Patience rounds (0 disables early stopping)
 * \param early_stopping_mode 0=none, 1=mean across folds, 2=per-fold independent early stopping
 * \param return_oof Non-zero to populate out_oof_preds for CV fold members
 * \param oof_raw_score Non-zero to write raw margins instead of probabilities into out_oof_preds
 * \param valid_metric_kind 0=L2 (MSE), 1=RMSE, 2=binary_logloss, 3=binary_focal,
 *                          4=binary_logloss_calibrated, 5=binary_focal_calibrated,
 *                          6=multi_logloss, 7=multi_error, 8=ndcg, 9=binary_average_precision, 10=binary_auc,
 *                          11=cross_entropy (soft labels in [0, 1]; objective=cross_entropy only)
 * \param[out] out_boosters Pre-allocated array of K BoosterHandles
 * \param[out] out_best_iterations Optional array of K ints receiving 1-based best iteration per member
 * \param[out] out_global_best_iteration Optional output receiving 1-based global best iteration
 * \param[out] out_completed_iterations Optional output receiving completed iterations count
 * \param[out] out_valid_metrics Optional buffer of size ``max_member_iters * K`` receiving row-major valid metrics
 * \param[out] out_oof_preds Optional row-major buffer of size ``num_data * num_class`` receiving OOF predictions
 * \param[out] out_member_train_priors Optional buffer of size K receiving effective positive training priors
 * \param[out] out_stats_ints Optional buffer of 7 ints receiving run diagnostics
 * \param[out] out_stats_doubles Optional buffer of 3 doubles receiving VRAM/timing diagnostics
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainCUDA(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles);

/*!
 * \brief Extended ``FLC_EnsembleTrainCUDA`` adding optional per-member raw-feature masks and 2-D multi-family OOF output.
 *
 * \param train_data Constructed training Dataset handle
 * \param base_parameters LightGBM-style base parameter string
 * \param num_members Number of ensemble members K (> 0)
 * \param member_param_overrides Optional length-K array of per-member parameter override strings
 * \param member_row_policies Optional length-K array of ``RowMultPolicy`` codes
 * \param member_fold_ids Array of K holdout fold indices (-1 = none; nullable). A member with a fold index
 *        is a CV member whatever its row policy: policy 3 trains on all non-held-out rows, and any other
 *        policy is applied to the member's training rows only (held-out rows stay unresampled for
 *        validation and OOF; RUS/ROS class counts exclude the held-out fold)
 * \param member_row_params Array of K floats/doubles: subsample fraction or RUS/ROS target ratio
 *        (<= 0 = auto, resolved from the member's own training rows; nullable)
 * \param member_row_stochastic Array of K ints: non-zero for stochastic Poisson ROS (nullable => 1)
 * \param member_seeds Array of K uint32 seeds for Philox row_mult generation (nullable)
 * \param member_max_iterations Array of K per-member max rounds (<=0 uses num_iterations; nullable)
 * \param member_feature_masks Optional row-major uint8 array of shape ``(num_members, num_total_features)``
 *                             where non-zero allows a raw feature for member ``k`` and 0 excludes it.
 *                             Pass ``nullptr`` to allow all features for every member.
 * \param member_oof_groups Optional length-``num_members`` array of group indices in ``[0, num_oof_groups)``.
 *                          When non-null and ``num_oof_groups > 1``, ``out_oof_preds`` receives a row-major
 *                          ``(num_oof_groups, num_data)`` OOF matrix.
 * \param num_oof_groups Number of OOF output rows (``<= 1`` for legacy 1-D ``num_data`` output).
 * \param member_apply_base_row_mult Optional length-K uint8 flags (non-zero applies ``base_row_mult`` to member k;
 *                                   nullptr applies ``base_row_mult`` to all members when provided)
 * \param member_early_stopping_rounds Optional length-K per-member patience overrides (< 0 inherits
 *                                     ``early_stopping_rounds``; 0 disables ES for that member)
 * \param member_valid_metric_kinds Optional length-K per-member validation metric kind overrides (< 0 inherits
 *                                  ``valid_metric_kind``)
 * \param fold_ids Optional uint8 array of length num_data assigning each row to a CV fold (nullable)
 * \param base_row_mult Optional uint8 array of length num_data composed into every member's row_mult
 *        (e.g. Tomek Links keep mask from FLC_FindTomekLinks; nullable)
 * \param base_row_mult_exempt_fold Optional uint8 array of length num_data recording per-row exempt fold IDs
 *                                  (255 = no exemption; prevents held-out-label-driven removals)
 * \param shared_feature_sampling Non-zero to share feature_fraction mask across members per iteration
 * \param num_iterations Global maximum boosting iterations
 * \param early_stopping_rounds Patience rounds (0 disables early stopping)
 * \param early_stopping_mode 0=none, 1=mean across folds, 2=per-fold independent early stopping
 * \param return_oof Non-zero to populate out_oof_preds for CV fold members
 * \param oof_raw_score Non-zero to write raw margins instead of probabilities into out_oof_preds
 * \param valid_metric_kind 0=L2 (MSE), 1=RMSE, 2=binary_logloss, 3=binary_focal,
 *                          4=binary_logloss_calibrated, 5=binary_focal_calibrated,
 *                          6=multi_logloss, 7=multi_error, 8=ndcg, 9=binary_average_precision, 10=binary_auc,
 *                          11=cross_entropy (soft labels in [0, 1]; objective=cross_entropy only)
 * \param[out] out_boosters Pre-allocated array of K BoosterHandles
 * \param[out] out_best_iterations Optional array of K ints receiving 1-based best iteration per member
 * \param[out] out_global_best_iteration Optional output receiving 1-based global best iteration
 * \param[out] out_completed_iterations Optional output receiving completed iterations count
 * \param[out] out_valid_metrics Optional buffer of size ``max_member_iters * K`` receiving row-major valid metrics
 * \param[out] out_oof_preds Optional row-major buffer receiving OOF predictions of size
 *                           ``eff_oof_groups * num_data * num_class`` (``eff_oof_groups = num_oof_groups`` if
 *                           ``member_oof_groups != NULL && num_oof_groups > 0``, else ``1``)
 * \param[out] out_member_train_priors Optional buffer of size K receiving effective positive training priors
 * \param[out] out_stats_ints Optional buffer of 7 ints receiving run diagnostics
 * \param[out] out_stats_doubles Optional buffer of 3 doubles receiving VRAM/timing diagnostics
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainCUDAEx(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles);

/*!
 * \brief Extended ``FLC_EnsembleTrainCUDAEx`` adding optional per-member contiguous training row ranges
 *        ``[member_train_starts[k], member_train_ends[k])`` for expanding/rolling time-series CV splits,
 *        checked OOF buffer capacity, and multiclass (``multi_logloss``/``multi_error``) / ranking (``ndcg``)
 *        batched CUDA CV.
 *
 * \param train_data Constructed training Dataset handle
 * \param base_parameters LightGBM-style base parameter string
 * \param num_members Number of ensemble members K (> 0)
 * \param member_param_overrides Optional length-K array of per-member parameter override strings
 * \param member_row_policies Optional length-K array of ``RowMultPolicy`` codes
 * \param member_fold_ids Array of K holdout fold indices (-1 = none; nullable)
 * \param member_row_params Array of K floats/doubles: subsample fraction or RUS/ROS target ratio (nullable)
 * \param member_row_stochastic Array of K ints: non-zero for stochastic Poisson ROS (nullable => 1)
 * \param member_seeds Array of K uint32 seeds for Philox row_mult generation (nullable)
 * \param member_max_iterations Array of K per-member max rounds (<=0 uses num_iterations; nullable)
 * \param member_feature_masks Optional row-major uint8 array of shape ``(num_members, num_total_features)``
 * \param member_oof_groups Optional length-``num_members`` array of group indices in ``[0, num_oof_groups)``
 * \param num_oof_groups Number of OOF output groups (``<= 1`` for single-group output)
 * \param member_apply_base_row_mult Optional length-K uint8 flags controlling ``base_row_mult`` per member
 * \param member_early_stopping_rounds Optional length-K per-member patience overrides (< 0 inherits global)
 * \param member_valid_metric_kinds Optional length-K per-member validation metric kind overrides (< 0 inherits global)
 * \param member_train_starts Optional length-K array of inclusive training row starts; sentinel ``(-1, -1)``
 *                            for ``(start, end)`` falls back to ``fold_ids != fold_id``. Any non-negative
 *                            entry requires ``0 <= start < end <= num_data`` and ``row_policy == kFoldMask``.
 * \param member_train_ends Optional length-K array of exclusive training row ends (``-1`` paired with
 *                          ``start == -1`` falls back to ``fold_ids != fold_id``).
 * \param fold_ids Optional uint8 array of length num_data assigning each row to a CV fold (nullable)
 * \param base_row_mult Optional uint8 array of length num_data composed into every member's row_mult (nullable)
 * \param base_row_mult_exempt_fold Optional uint8 array of length num_data recording per-row exempt fold IDs (nullable)
 * \param shared_feature_sampling Non-zero to share feature_fraction mask across members per iteration
 * \param num_iterations Global maximum boosting iterations
 * \param early_stopping_rounds Patience rounds (0 disables early stopping)
 * \param early_stopping_mode 0=none, 1=mean across folds, 2=per-fold independent early stopping
 * \param return_oof Non-zero to populate out_oof_preds for CV fold members
 * \param oof_raw_score Non-zero to write raw margins instead of probabilities into out_oof_preds
 * \param valid_metric_kind 0=L2 (MSE), 1=RMSE, 2=binary_logloss, 3=binary_focal,
 *                          4=binary_logloss_calibrated, 5=binary_focal_calibrated,
 *                          6=multi_logloss, 7=multi_error, 8=ndcg, 9=binary_average_precision, 10=binary_auc,
 *                          11=cross_entropy (soft labels in [0, 1]; objective=cross_entropy only)
 * \param[out] out_boosters Pre-allocated array of K BoosterHandles
 * \param[out] out_best_iterations Optional array of K ints receiving 1-based best iteration per member
 * \param[out] out_global_best_iteration Optional output receiving 1-based global best iteration
 * \param[out] out_completed_iterations Optional output receiving completed iterations count
 * \param[out] out_valid_metrics Optional buffer of size ``max_member_iters * K`` receiving row-major valid metrics
 * \param[out] out_oof_preds Optional row-major buffer receiving OOF predictions of size
 *                           ``eff_oof_groups * num_data * num_class``
 * \param out_oof_preds_cap Capacity in doubles of ``out_oof_preds`` (must be >= ``eff_oof_groups * num_data * num_class``
 *                          when ``return_oof != 0`` and ``out_oof_preds != NULL``; negative skips capacity check).
 * \param[out] out_member_train_priors Optional buffer of size K receiving effective positive training priors
 * \param[out] out_stats_ints Optional buffer of 7 ints receiving run diagnostics
 * \param[out] out_stats_doubles Optional buffer of 3 doubles receiving VRAM/timing diagnostics
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainCUDAEx2(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const int32_t* member_train_starts,
    const int32_t* member_train_ends,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles);

/*!
 * \brief Extended ``FLC_EnsembleTrainCUDAEx2`` adding an optional native wall-clock time limit.
 *
 * When ``time_limit_sec > 0``, Phase 1/2 GPU slot schedulers and lockstep loops stop launching new
 * iterations cleanly at the deadline, preserving each trained member's best validation checkpoint.
 * Unstarted zero-tree CV members report NaN OOF entries.
 *
 * \param train_data Constructed training Dataset handle
 * \param base_parameters LightGBM-style base parameter string
 * \param num_members Number of ensemble members K (> 0)
 * \param member_param_overrides Optional length-K array of per-member parameter override strings
 * \param member_row_policies Optional length-K array of ``RowMultPolicy`` codes
 * \param member_fold_ids Array of K holdout fold indices (-1 = none; nullable)
 * \param member_row_params Array of K floats/doubles: subsample fraction or RUS/ROS target ratio (nullable)
 * \param member_row_stochastic Array of K ints: non-zero for stochastic Poisson ROS (nullable => 1)
 * \param member_seeds Array of K uint32 seeds for Philox row_mult generation (nullable)
 * \param member_max_iterations Array of K per-member max rounds (<=0 uses num_iterations; nullable)
 * \param member_feature_masks Optional row-major uint8 array of shape ``(num_members, num_total_features)``
 * \param member_oof_groups Optional length-``num_members`` array of group indices in ``[0, num_oof_groups)``
 * \param num_oof_groups Number of OOF output groups (``<= 1`` for single-group output)
 * \param member_apply_base_row_mult Optional length-K uint8 flags controlling ``base_row_mult`` per member
 * \param member_early_stopping_rounds Optional length-K per-member patience overrides (< 0 inherits global)
 * \param member_valid_metric_kinds Optional length-K per-member validation metric kind overrides (< 0 inherits global)
 * \param member_train_starts Optional length-K array of inclusive training row starts (sentinel ``-1``)
 * \param member_train_ends Optional length-K array of exclusive training row ends (sentinel ``-1``)
 * \param fold_ids Optional uint8 array of length num_data assigning each row to a CV fold (nullable)
 * \param base_row_mult Optional uint8 array of length num_data composed into every member's row_mult (nullable)
 * \param base_row_mult_exempt_fold Optional uint8 array of length num_data recording per-row exempt fold IDs (nullable)
 * \param shared_feature_sampling Non-zero to share feature_fraction mask across members per iteration
 * \param num_iterations Global maximum boosting iterations
 * \param early_stopping_rounds Patience rounds (0 disables early stopping)
 * \param early_stopping_mode 0=none, 1=mean across folds, 2=per-fold independent early stopping
 * \param return_oof Non-zero to populate out_oof_preds for CV fold members
 * \param oof_raw_score Non-zero to write raw margins instead of probabilities into out_oof_preds
 * \param valid_metric_kind 0=L2 (MSE), 1=RMSE, 2=binary_logloss, 3=binary_focal,
 *                          4=binary_logloss_calibrated, 5=binary_focal_calibrated,
 *                          6=multi_logloss, 7=multi_error, 8=ndcg, 9=binary_average_precision, 10=binary_auc,
 *                          11=cross_entropy (soft labels in [0, 1]; objective=cross_entropy only)
 * \param time_limit_sec Wall-clock budget in seconds (``0`` = unlimited; must be finite and ``>= 0``).
 * \param[out] out_boosters Pre-allocated array of K BoosterHandles (caller must free with ``FLC_BoosterFree``)
 * \param[out] out_best_iterations Optional array of K ints receiving 1-based best iteration per member
 * \param[out] out_global_best_iteration Optional output receiving 1-based global best iteration
 * \param[out] out_completed_iterations Optional output receiving completed iterations count
 * \param[out] out_valid_metrics Optional buffer of size ``max_member_iters * K`` receiving row-major valid metrics
 * \param[out] out_oof_preds Optional row-major buffer receiving OOF predictions of size
 *                           ``eff_oof_groups * num_data * num_class``
 * \param out_oof_preds_cap Capacity in doubles of ``out_oof_preds`` (must be >= ``eff_oof_groups * num_data * num_class``
 *                          when ``return_oof != 0`` and ``out_oof_preds != NULL``; negative skips capacity check).
 * \param[out] out_member_train_priors Optional buffer of size K receiving effective positive training priors
 * \param[out] out_stats_ints Optional buffer of 7 ints receiving run diagnostics
 * \param[out] out_stats_doubles Optional buffer of 3 doubles receiving VRAM/timing diagnostics
 * \param[out] out_time_limit_reached Optional int receiving ``1`` if the deadline stopped training early, else ``0``.
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainCUDAEx3(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const int32_t* member_train_starts,
    const int32_t* member_train_ends,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    double time_limit_sec,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles,
    int* out_time_limit_reached);

/*!
 * \brief Merge K single-output boosters into one booster:
 *        strided_members == 0: margin_mean (concatenated trees with member k leaves scaled by weights[k]).
 *        strided_members == 1: per-member raw outputs (num_tree_per_iteration = K, zero-stump padded).
 *        num_iterations: optional array of length K (<= 0 uses all trees of member k).
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleMergeBoosters(
    const BoosterHandle* member_handles,
    int num_members,
    const double* weights,
    const int* num_iterations,
    int strided_members,
    BoosterHandle* out_booster);

/*!
 * \brief Assign each row to a cross-validation fold in ``[0, nfold - 1]`` natively in C++.
 *
 * Supports K-Fold (``C_API_CV_FOLD_KFOLD``), Stratified K-Fold (``C_API_CV_FOLD_STRATIFIED``),
 * and Group K-Fold (``C_API_CV_FOLD_GROUP``) with deterministic cross-platform MT19937 shuffling
 * matching NumPy's ``RandomState(seed).permutation`` bit-for-bit.
 *
 * \param num_data Number of rows (>= 2)
 * \param nfold Number of folds in ``[2, num_data]``
 * \param mode Fold strategy: ``C_API_CV_FOLD_KFOLD``, ``C_API_CV_FOLD_STRATIFIED``, or ``C_API_CV_FOLD_GROUP``
 * \param shuffle Non-zero to shuffle deterministically with ``seed``
 * \param seed 64-bit random seed used when ``shuffle != 0``
 * \param labels Optional array of ``num_data`` finite discrete integer class labels (required for ``C_API_CV_FOLD_STRATIFIED``)
 * \param groups Optional array of ``num_data`` int64 group IDs (required for ``C_API_CV_FOLD_GROUP``)
 * \param[out] out_fold_ids Pre-allocated array of ``num_data`` int32 fold indices in ``[0, nfold - 1]``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BuildFoldIds(int64_t num_data,
                                      int32_t nfold,
                                      int mode,
                                      int shuffle,
                                      uint64_t seed,
                                      const double* labels,
                                      const int64_t* groups,
                                      int32_t* out_fold_ids);

/*!
 * \brief Build cross-validation fold IDs directly from a constructed Dataset handle.
 *
 * Reads labels (for ``C_API_CV_FOLD_STRATIFIED``) or query group boundaries (for ``C_API_CV_FOLD_GROUP``)
 * directly from the Dataset metadata natively in C++ without external dependencies.
 *
 * \param handle Handle of Dataset
 * \param nfold Number of folds in ``[2, num_data]``
 * \param mode Fold strategy: ``C_API_CV_FOLD_KFOLD``, ``C_API_CV_FOLD_STRATIFIED``, or ``C_API_CV_FOLD_GROUP``
 * \param shuffle Non-zero to shuffle deterministically with ``seed``
 * \param seed 64-bit random seed used when ``shuffle != 0``
 * \param[out] out_fold_ids Pre-allocated array of ``num_data`` int32 fold indices in ``[0, nfold - 1]``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BuildFoldIdsFromDataset(DatasetHandle handle,
                                                 int32_t nfold,
                                                 int mode,
                                                 int shuffle,
                                                 uint64_t seed,
                                                 int32_t* out_fold_ids);

/*!
 * \brief Compute expanding or rolling chronological time-series CV split ranges natively in C++.
 *
 * Matches ``sklearn.model_selection.TimeSeriesSplit`` boundaries exactly.
 *
 * \param num_data Number of rows (must be > n_splits)
 * \param n_splits Number of chronological splits (>= 2)
 * \param max_train_size Maximum rolling training window size (> 0), or <= 0 for expanding window
 * \param test_size Explicit validation window size (> 0), or <= 0 for automatic ``num_data / (n_splits + 1)``
 * \param gap Number of rows excluded between the end of each training window and start of its validation window (>= 0)
 * \param[out] out_train_starts Pre-allocated int32 array of length ``n_splits`` (inclusive)
 * \param[out] out_train_ends Pre-allocated int32 array of length ``n_splits`` (exclusive)
 * \param[out] out_test_starts Pre-allocated int32 array of length ``n_splits`` (inclusive)
 * \param[out] out_test_ends Pre-allocated int32 array of length ``n_splits`` (exclusive)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BuildTimeSeriesSplits(int32_t num_data,
                                               int32_t n_splits,
                                               int32_t max_train_size,
                                               int32_t test_size,
                                               int32_t gap,
                                               int32_t* out_train_starts,
                                               int32_t* out_train_ends,
                                               int32_t* out_test_starts,
                                               int32_t* out_test_ends);

/*!
 * \brief Classify a single ensemble member parameter override key (resolving all Falcata aliases).
 *
 * The ``C_API_ENSEMBLE_OVERRIDE_*`` policy implemented in ``ensemble_override_policy.hpp`` is
 * the single source of truth shared across C++ and Python bindings.
 *
 * \param param_name Parameter name or alias
 * \param[out] out_class Receives ``C_API_ENSEMBLE_OVERRIDE_{FREE,WORK,SHAPE,IMMUTABLE}``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleClassifyOverride(const char* param_name, int* out_class);

/*!
 * \brief Classify multiple ensemble member parameter override keys in a single call.
 * \param num_keys Number of keys (>= 0)
 * \param keys Array of ``num_keys`` parameter names/aliases
 * \param[out] out_classes Array of ``num_keys`` ints receiving ``C_API_ENSEMBLE_OVERRIDE_*`` codes
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleClassifyOverrides(int num_keys,
                                                   const char* const* keys,
                                                   int* out_classes);

/*!
 * \brief Train K single-output GBDT/RF/DART ensemble members natively on CPU sharing one Dataset.
 *
 * Uses the same row-multiplicity policies, early stopping modes (0=none, 1=mean across folds,
 * 2=per fold), OOF snapshotting, and output contract as ``FLC_EnsembleTrainCUDA`` so CPU and
 * CUDA ensembles share a unified C ABI. Supports regression (L2), binary, and focal objectives.
 *
 * \param train_data Constructed training Dataset handle
 * \param base_parameters LightGBM-style base parameter string
 * \param num_members Number of ensemble members K (> 0)
 * \param member_param_overrides Optional length-K array of per-member parameter override strings
 * \param member_row_policies Optional length-K array of ``RowMultPolicy`` codes
 * \param member_fold_ids Optional length-K holdout fold indices (-1 = none); composes with any row policy
 *        exactly as in ``FLC_EnsembleTrainCUDA``
 * \param member_row_params Optional length-K policy parameters (subsample fraction or target ratio; <= 0 = auto
 *        for RUS/ROS)
 * \param member_row_stochastic Optional length-K flags for stochastic ROS
 * \param member_seeds Optional length-K RNG seeds for member row multiplicity generation
 * \param member_max_iterations Optional length-K per-member iteration caps (<= 0 uses ``num_iterations``)
 * \param fold_ids Optional length-N uint8 fold assignments for CV holdout & OOF
 * \param base_row_mult Optional length-N uint8 base row multiplicities composed with member policies
 * \param num_iterations Maximum boosting iterations (> 0)
 * \param early_stopping_rounds Early stopping patience (0 disables early stopping)
 * \param early_stopping_mode 0 = none, 1 = mean across folds, 2 = per fold
 * \param return_oof Non-zero to write OOF predictions into ``out_oof_preds``
 * \param oof_raw_score Non-zero to write raw margins instead of probabilities for binary/focal
 * \param valid_metric_kind 0 = L2, 1 = RMSE, 2 = binary logloss, 3 = binary focal,
 *                          4 = calibrated binary logloss, 5 = calibrated binary focal,
 *                          9 = binary average precision (PR-AUC), 11 = cross_entropy (soft labels in
 *                          [0, 1]; objective=cross_entropy only)
 * \param[out] out_boosters Pre-allocated length-K array receiving trained Booster handles
 * \param[out] out_best_iterations Optional length-K array receiving 1-based best iterations (0 if no ES)
 * \param[out] out_global_best_iteration Optional 1-based best iteration when ``early_stopping_mode == 1``
 * \param[out] out_completed_iterations Optional number of completed iterations
 * \param[out] out_valid_metrics Optional row-major validation metric grid; caller must allocate
 *                               ``num_iterations * K`` doubles (only the first
 *                               ``completed_iterations * K`` entries are written)
 * \param[out] out_oof_preds Optional length-N out-of-fold prediction buffer (rows outside every
 *                           validation fold are zero-initialized)
 * \param[out] out_member_train_priors Optional length-K effective positive training priors
 * \param[out] out_stats_ints Optional length-7 integer run statistics array
 * \param[out] out_stats_doubles Optional length-3 floating-point run statistics array
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainCPU(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles);

/*!
 * \brief Extended ``FLC_EnsembleTrainCPU`` adding optional per-member raw-feature masks and 2-D multi-family OOF output.
 *
 * \param train_data Constructed training Dataset handle
 * \param base_parameters LightGBM-style base parameter string
 * \param num_members Number of ensemble members K (> 0)
 * \param member_param_overrides Optional length-K array of per-member parameter override strings
 * \param member_row_policies Optional length-K array of ``RowMultPolicy`` codes
 * \param member_fold_ids Optional length-K holdout fold indices (-1 = none); composes with any row policy
 *        exactly as in ``FLC_EnsembleTrainCUDA``
 * \param member_row_params Optional length-K policy parameters (subsample fraction or target ratio; <= 0 = auto
 *        for RUS/ROS)
 * \param member_row_stochastic Optional length-K flags for stochastic ROS
 * \param member_seeds Optional length-K RNG seeds for member row multiplicity generation
 * \param member_max_iterations Optional length-K per-member iteration caps (<= 0 uses ``num_iterations``)
 * \param member_feature_masks Optional row-major uint8 array of shape ``(num_members, num_total_features)``
 *                             where non-zero allows a raw feature for member ``k`` and 0 excludes it.
 *                             Pass ``nullptr`` to allow all features for every member.
 * \param member_oof_groups Optional length-``num_members`` array of group indices in ``[0, num_oof_groups)``.
 *                          When non-null and ``num_oof_groups > 1``, ``out_oof_preds`` receives a row-major
 *                          ``(num_oof_groups, num_data)`` OOF matrix.
 * \param num_oof_groups Number of OOF output rows (``<= 1`` for legacy 1-D ``num_data`` output).
 * \param member_apply_base_row_mult Optional length-K uint8 flags (non-zero applies ``base_row_mult`` to member k;
 *                                   nullptr applies ``base_row_mult`` to all members when provided)
 * \param member_early_stopping_rounds Optional length-K per-member patience overrides (< 0 inherits
 *                                     ``early_stopping_rounds``; 0 disables ES for that member)
 * \param member_valid_metric_kinds Optional length-K per-member validation metric kind overrides (< 0 inherits
 *                                  ``valid_metric_kind``)
 * \param fold_ids Optional length-N uint8 fold assignments for CV holdout & OOF
 * \param base_row_mult Optional length-N uint8 base row multiplicities composed with member policies
 * \param base_row_mult_exempt_fold Optional length-N uint8 per-row exempt fold IDs (255 = no exemption)
 * \param num_iterations Maximum boosting iterations (> 0)
 * \param early_stopping_rounds Early stopping patience (0 disables early stopping)
 * \param early_stopping_mode 0 = none, 1 = mean across folds, 2 = per fold
 * \param return_oof Non-zero to write OOF predictions into ``out_oof_preds``
 * \param oof_raw_score Non-zero to write raw margins instead of probabilities for binary/focal
 * \param valid_metric_kind 0 = L2, 1 = RMSE, 2 = binary logloss, 3 = binary focal,
 *                          4 = calibrated binary logloss, 5 = calibrated binary focal,
 *                          9 = binary average precision (PR-AUC), 11 = cross_entropy (soft labels in
 *                          [0, 1]; objective=cross_entropy only)
 * \param[out] out_boosters Pre-allocated length-K array receiving trained Booster handles
 * \param[out] out_best_iterations Optional length-K array receiving 1-based best iterations (0 if no ES)
 * \param[out] out_global_best_iteration Optional 1-based best iteration when ``early_stopping_mode == 1``
 * \param[out] out_completed_iterations Optional number of completed iterations
 * \param[out] out_valid_metrics Optional row-major validation metric grid; caller must allocate
 *                               ``num_iterations * K`` doubles (only the first
 *                               ``completed_iterations * K`` entries are written)
 * \param[out] out_oof_preds Optional out-of-fold prediction buffer (``num_data`` or ``num_oof_groups * num_data``)
 * \param[out] out_member_train_priors Optional length-K effective positive training priors
 * \param[out] out_stats_ints Optional length-7 integer run statistics array
 * \param[out] out_stats_doubles Optional length-3 floating-point run statistics array
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainCPUEx(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles);

/*!
 * \brief Extended ``FLC_EnsembleTrainCPUEx`` adding an optional native wall-clock time limit.
 *
 * \param train_data Constructed training Dataset handle
 * \param base_parameters LightGBM-style base parameter string
 * \param num_members Number of ensemble members K (> 0)
 * \param member_param_overrides Optional length-K array of per-member parameter override strings
 * \param member_row_policies Optional length-K array of ``RowMultPolicy`` codes
 * \param member_fold_ids Optional length-K holdout fold indices (-1 = none)
 * \param member_row_params Optional length-K policy parameters (subsample fraction or target ratio)
 * \param member_row_stochastic Optional length-K flags for stochastic ROS
 * \param member_seeds Optional length-K RNG seeds for member row multiplicity generation
 * \param member_max_iterations Optional length-K per-member iteration caps (<= 0 uses ``num_iterations``)
 * \param member_feature_masks Optional row-major uint8 array of shape ``(num_members, num_total_features)``
 * \param member_oof_groups Optional length-``num_members`` array of group indices in ``[0, num_oof_groups)``
 * \param num_oof_groups Number of OOF output rows (``<= 1`` for legacy 1-D ``num_data`` output)
 * \param member_apply_base_row_mult Optional length-K uint8 flags controlling ``base_row_mult`` per member
 * \param member_early_stopping_rounds Optional length-K per-member patience overrides (< 0 inherits global)
 * \param member_valid_metric_kinds Optional length-K per-member validation metric kind overrides (< 0 inherits global)
 * \param fold_ids Optional length-N uint8 fold assignments for CV holdout & OOF
 * \param base_row_mult Optional length-N uint8 base row multiplicities composed with member policies
 * \param base_row_mult_exempt_fold Optional length-N uint8 per-row exempt fold IDs (255 = no exemption)
 * \param num_iterations Maximum boosting iterations (> 0)
 * \param early_stopping_rounds Early stopping patience (0 disables early stopping)
 * \param early_stopping_mode 0 = none, 1 = mean across folds, 2 = per fold
 * \param return_oof Non-zero to write OOF predictions into ``out_oof_preds`` (NaN for 0-tree CV members)
 * \param oof_raw_score Non-zero to write raw margins instead of probabilities for binary/focal
 * \param valid_metric_kind 0 = L2, 1 = RMSE, 2 = binary logloss, 3 = binary focal,
 *                          4 = calibrated binary logloss, 5 = calibrated binary focal,
 *                          9 = binary average precision (PR-AUC), 11 = cross_entropy (soft labels in
 *                          [0, 1]; objective=cross_entropy only)
 * \param time_limit_sec Wall-clock budget in seconds (``0`` = unlimited; must be finite and ``>= 0``).
 * \param[out] out_boosters Pre-allocated length-K array receiving trained Booster handles (caller frees with ``FLC_BoosterFree``)
 * \param[out] out_best_iterations Optional length-K array receiving 1-based best iterations (0 if no ES)
 * \param[out] out_global_best_iteration Optional 1-based best iteration when ``early_stopping_mode == 1``
 * \param[out] out_completed_iterations Optional number of completed iterations
 * \param[out] out_valid_metrics Optional row-major validation metric grid of capacity ``num_iterations * K`` doubles
 * \param[out] out_oof_preds Optional out-of-fold prediction buffer (``num_data`` or ``num_oof_groups * num_data``)
 * \param[out] out_member_train_priors Optional length-K effective positive training priors
 * \param[out] out_stats_ints Optional length-7 integer run statistics array
 * \param[out] out_stats_doubles Optional length-3 floating-point run statistics array
 * \param[out] out_time_limit_reached Optional int receiving ``1`` if the deadline stopped training early, else ``0``.
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainCPUEx2(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    double time_limit_sec,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles,
    int* out_time_limit_reached);

/*!
 * \brief Extended ``FLC_EnsembleTrainCPUEx2`` adding explicit contiguous training row ranges
 *        (``member_train_starts`` / ``member_train_ends``), ``shared_feature_sampling``,
 *        multiclass support (``valid_metric_kind`` 6=multi_logloss, 7=multi_error),
 *        ranking support (query-group Datasets, ``valid_metric_kind`` 8=ndcg, which requires one
 *        ``eval_at`` cutoff and folds that keep queries whole), and
 *        ``out_oof_preds_cap`` matching ``FLC_EnsembleTrainCUDAEx3``'s exact ABI.
 * \param train_data Handle of training Dataset.
 * \param base_parameters Space-separated base parameter string shared across members.
 * \param num_members Number of ensemble members ``K >= 1``.
 * \param member_param_overrides Array of ``K`` per-member parameter override strings (optional).
 * \param member_row_policies Array of ``K`` row-sampling policy enum codes.
 * \param member_fold_ids Array of ``K`` fold IDs (``-1`` for non-CV members).
 * \param member_row_params Array of ``K`` row-policy parameters (subsample fraction or balance ratio).
 * \param member_row_stochastic Array of ``K`` flags for stochastic ROS rounding.
 * \param member_seeds Array of ``K`` per-member random seeds.
 * \param member_max_iterations Array of ``K`` per-member iteration caps (``<= 0`` uses ``num_iterations``).
 * \param member_feature_masks Optional ``K * num_total_features`` uint8 allowed-feature mask.
 * \param member_oof_groups Optional length-``K`` OOF group index array.
 * \param num_oof_groups Number of OOF groups ``G >= 1``.
 * \param member_apply_base_row_mult Optional length-``K`` flags gating ``base_row_mult`` per member.
 * \param member_early_stopping_rounds Optional length-``K`` per-member early-stopping overrides.
 * \param member_valid_metric_kinds Optional length-``K`` per-member validation metric kind overrides.
 * \param member_train_starts Optional length-``K`` inclusive training row starts (``< 0`` disables).
 * \param member_train_ends Optional length-``K`` exclusive training row ends (``< 0`` disables).
 * \param fold_ids Optional length-``num_data`` uint8 fold assignments (``255`` = unvalidated burn-in/gap).
 * \param base_row_mult Optional length-``num_data`` uint8 base row multiplicities.
 * \param base_row_mult_exempt_fold Optional length-``num_data`` uint8 fold exemption mask.
 * \param shared_feature_sampling Non-zero to draw one shared feature subset per tree across members.
 * \param num_iterations Maximum boosting iterations.
 * \param early_stopping_rounds Early-stopping patience (``<= 0`` disables).
 * \param early_stopping_mode 0=none, 1=mean across folds, 2=per fold.
 * \param return_oof Non-zero to write out-of-fold predictions to ``out_oof_preds``.
 * \param oof_raw_score Non-zero to return raw margins instead of probabilities/transformed predictions.
 * \param valid_metric_kind Validation metric kind (0=l2, 1=rmse, 2=binary_logloss, 3=binary_focal, 6=multi_logloss, 7=multi_error, 8=ndcg, 9=binary_ap, 10=binary_auc, 11=cross_entropy for soft labels in [0, 1] with objective=cross_entropy).
 * \param time_limit_sec Wall-clock budget in seconds (``0`` = unlimited; must be finite and ``>= 0``).
 * \param out_boosters Output array of ``K`` newly allocated ``BoosterHandle``s.
 * \param out_best_iterations Optional length-``K`` output best iteration per member.
 * \param out_global_best_iteration Optional output global best iteration.
 * \param out_completed_iterations Optional output completed iteration count.
 * \param out_valid_metrics Optional ``num_iterations * K`` row-major validation metric output.
 * \param out_oof_preds Optional OOF prediction buffer of size ``num_oof_groups * num_data * num_class``.
 * \param out_oof_preds_cap Capacity (in doubles) of ``out_oof_preds`` (``< 0`` disables check).
 * \param out_member_train_priors Optional length-``K`` training positive prior output.
 * \param out_stats_ints Optional length-7 integer telemetry array.
 * \param out_stats_doubles Optional length-3 double telemetry array.
 * \param out_time_limit_reached Optional output flag set to 1 if ``time_limit_sec`` stopped training.
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainCPUEx3(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const int32_t* member_train_starts,
    const int32_t* member_train_ends,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    double time_limit_sec,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles,
    int* out_time_limit_reached);

/*!
 * \brief Train K ensemble members natively on Apple Silicon Metal GPU sharing one parent Dataset.
 *
 * Mirrors ``FLC_EnsembleTrainCPU``'s exact row-sampling, early-stopping (0=none, 1=mean across folds,
 * 2=per fold), OOF snapshotting, and output contract while executing tree learning on ``device_type=metal``.
 * Requires a Metal build (``-DUSE_METAL=ON``).
 *
 * \param train_data Handle of training Dataset.
 * \param base_parameters Space-separated base parameter string shared across members.
 * \param num_members Number of ensemble members ``K >= 1``.
 * \param member_param_overrides Array of ``K`` per-member parameter override strings (optional).
 * \param member_row_policies Array of ``K`` row-sampling policy enum codes.
 * \param member_fold_ids Array of ``K`` fold IDs (``-1`` for non-CV members).
 * \param member_row_params Array of ``K`` row-policy parameters (subsample fraction or balance ratio).
 * \param member_row_stochastic Array of ``K`` flags for stochastic ROS rounding.
 * \param member_seeds Array of ``K`` per-member random seeds.
 * \param member_max_iterations Array of ``K`` per-member iteration caps (``<= 0`` uses ``num_iterations``).
 * \param fold_ids Optional length-``num_data`` uint8 fold assignments.
 * \param base_row_mult Optional length-``num_data`` uint8 base row multiplicities.
 * \param num_iterations Maximum boosting iterations.
 * \param early_stopping_rounds Early-stopping patience (``<= 0`` disables).
 * \param early_stopping_mode 0=none, 1=mean across folds, 2=per fold.
 * \param return_oof Non-zero to write out-of-fold predictions to ``out_oof_preds``.
 * \param oof_raw_score Non-zero to return raw margins instead of probabilities/transformed predictions.
 * \param valid_metric_kind Validation metric kind (0=l2, 1=rmse, 2=binary_logloss, 3=binary_focal, 6=multi_logloss, 7=multi_error, 9=binary_ap, 10=binary_auc, 11=cross_entropy for soft labels in [0, 1] with objective=cross_entropy).
 * \param out_boosters Output array of ``K`` newly allocated ``BoosterHandle``s.
 * \param out_best_iterations Optional length-``K`` output best iteration per member.
 * \param out_global_best_iteration Optional output global best iteration.
 * \param out_completed_iterations Optional output completed iteration count.
 * \param out_valid_metrics Optional ``num_iterations * K`` row-major validation metric output.
 * \param out_oof_preds Optional OOF prediction buffer.
 * \param out_member_train_priors Optional length-``K`` training positive prior output.
 * \param out_stats_ints Optional length-7 integer telemetry array.
 * \param out_stats_doubles Optional length-3 double telemetry array.
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainMetal(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles);

/*!
 * \brief Full-featured Apple Silicon Metal ensemble trainer matching ``FLC_EnsembleTrainCPUEx3`` and
 *        ``FLC_EnsembleTrainCUDAEx3``'s exact ABI.
 *
 * Trains ``K`` ensemble members natively on ``device_type=metal`` with full support for per-member
 * overrides, row sampling / imbalance policies, feature masks, multi-group OOF, contiguous training
 * row ranges, ``shared_feature_sampling``, multiclass objectives, early stopping, and native
 * wall-clock time limits. Requires a Metal build (``-DUSE_METAL=ON``).
 *
 * \param train_data Handle of training Dataset.
 * \param base_parameters Space-separated base parameter string shared across members.
 * \param num_members Number of ensemble members ``K >= 1``.
 * \param member_param_overrides Array of ``K`` per-member parameter override strings (optional).
 * \param member_row_policies Array of ``K`` row-sampling policy enum codes.
 * \param member_fold_ids Array of ``K`` fold IDs (``-1`` for non-CV members).
 * \param member_row_params Array of ``K`` row-policy parameters (subsample fraction or balance ratio).
 * \param member_row_stochastic Array of ``K`` flags for stochastic ROS rounding.
 * \param member_seeds Array of ``K`` per-member random seeds.
 * \param member_max_iterations Array of ``K`` per-member iteration caps (``<= 0`` uses ``num_iterations``).
 * \param member_feature_masks Optional ``K * num_total_features`` uint8 allowed-feature mask.
 * \param member_oof_groups Optional length-``K`` OOF group index array.
 * \param num_oof_groups Number of OOF groups ``G >= 1``.
 * \param member_apply_base_row_mult Optional length-``K`` flags gating ``base_row_mult`` per member.
 * \param member_early_stopping_rounds Optional length-``K`` per-member early-stopping overrides.
 * \param member_valid_metric_kinds Optional length-``K`` per-member validation metric kind overrides.
 * \param member_train_starts Optional length-``K`` inclusive training row starts (``< 0`` disables).
 * \param member_train_ends Optional length-``K`` exclusive training row ends (``< 0`` disables).
 * \param fold_ids Optional length-``num_data`` uint8 fold assignments (``255`` = unvalidated burn-in/gap).
 * \param base_row_mult Optional length-``num_data`` uint8 base row multiplicities.
 * \param base_row_mult_exempt_fold Optional length-``num_data`` uint8 fold exemption mask.
 * \param shared_feature_sampling Non-zero to draw one shared feature subset per tree across members.
 * \param num_iterations Maximum boosting iterations.
 * \param early_stopping_rounds Early-stopping patience (``<= 0`` disables).
 * \param early_stopping_mode 0=none, 1=mean across folds, 2=per fold.
 * \param return_oof Non-zero to write out-of-fold predictions to ``out_oof_preds``.
 * \param oof_raw_score Non-zero to return raw margins instead of probabilities/transformed predictions.
 * \param valid_metric_kind Validation metric kind (0=l2, 1=rmse, 2=binary_logloss, 3=binary_focal, 6=multi_logloss, 7=multi_error, 9=binary_ap, 10=binary_auc, 11=cross_entropy for soft labels in [0, 1] with objective=cross_entropy).
 * \param time_limit_sec Wall-clock budget in seconds (``0`` = unlimited; must be finite and ``>= 0``).
 * \param out_boosters Output array of ``K`` newly allocated ``BoosterHandle``s.
 * \param out_best_iterations Optional length-``K`` output best iteration per member.
 * \param out_global_best_iteration Optional output global best iteration.
 * \param out_completed_iterations Optional output completed iteration count.
 * \param out_valid_metrics Optional ``num_iterations * K`` row-major validation metric output.
 * \param out_oof_preds Optional OOF prediction buffer of size ``num_oof_groups * num_data * num_class``.
 * \param out_oof_preds_cap Capacity (in doubles) of ``out_oof_preds`` (``< 0`` disables check).
 * \param out_member_train_priors Optional length-``K`` training positive prior output.
 * \param out_stats_ints Optional length-7 integer telemetry array.
 * \param out_stats_doubles Optional length-3 double telemetry array.
 * \param out_time_limit_reached Optional output flag set to 1 if ``time_limit_sec`` stopped training.
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainMetalEx3(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_row_policies,
    const int* member_fold_ids,
    const double* member_row_params,
    const int* member_row_stochastic,
    const uint32_t* member_seeds,
    const int* member_max_iterations,
    const uint8_t* member_feature_masks,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* member_apply_base_row_mult,
    const int* member_early_stopping_rounds,
    const int* member_valid_metric_kinds,
    const int32_t* member_train_starts,
    const int32_t* member_train_ends,
    const uint8_t* fold_ids,
    const uint8_t* base_row_mult,
    const uint8_t* base_row_mult_exempt_fold,
    int shared_feature_sampling,
    int num_iterations,
    int early_stopping_rounds,
    int early_stopping_mode,
    int return_oof,
    int oof_raw_score,
    int valid_metric_kind,
    double time_limit_sec,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_global_best_iteration,
    int* out_completed_iterations,
    double* out_valid_metrics,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    double* out_member_train_priors,
    int* out_stats_ints,
    double* out_stats_doubles,
    int* out_time_limit_reached);

/*!
 * \brief Merge K single-output boosters (GBDT, DART, RF/ERT) into one booster with optional
 *        intercept folding and automatic zero-weight member pruning.
 *
 * In margin_mean mode (``strided_members == 0``), members with ``weights[k] == 0.0`` are pruned
 * (zero trees cloned), RF/``average_output`` members automatically fold ``1 / n_trees`` into
 * their leaf weights, and ``intercept`` is added to tree 0's leaves.
 *
 * \param member_handles Array of K Booster handles
 * \param num_members Number of members K (> 0)
 * \param weights Optional length-K array of member weights (NULL uses uniform ``1 / K``)
 * \param num_iterations Optional length-K iteration caps (<= 0 uses all trees of member k)
 * \param strided_members 0 = margin_mean (concatenated single-output), 1 = strided per-member raw outputs
 * \param intercept Scalar bias folded into the merged booster (must be 0.0 when ``strided_members != 0``)
 * \param[out] out_booster Receives the newly allocated merged Booster handle
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleMergeBoostersWithIntercept(
    const BoosterHandle* member_handles,
    int num_members,
    const double* weights,
    const int* num_iterations,
    int strided_members,
    double intercept,
    BoosterHandle* out_booster);

/*!
 * \brief Fit Non-Negative Ridge Regression natively in C++ on an ``(n_rows x n_models)`` OOF matrix.
 *
 * Minimizes ``(1/(2W)) sum_i w_i (X_i . w + b - y_i)^2 + (alpha/2) ||w||_2^2`` subject to
 * ``w >= 0`` (and optionally ``sum(w) == 1`` when ``simplex != 0``).
 *
 * \param X Row-major ``n_rows * n_models`` OOF prediction matrix
 * \param y Length-``n_rows`` target vector
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (may be NULL)
 * \param n_rows Number of rows (> 0)
 * \param n_models Number of candidate models (> 0)
 * \param alpha L2 regularization strength (>= 0)
 * \param fit_intercept Non-zero to fit an unconstrained intercept ``b``
 * \param simplex Non-zero to constrain weights onto the probability simplex ``{w >= 0, sum(w) = 1}``
 * \param max_iter Maximum solver iterations (<= 0 uses default 2000)
 * \param tol Convergence tolerance (<= 0 uses default 1e-10)
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_weights Pre-allocated length-``n_models`` output weights
 * \param[out] out_intercept Optional scalar output intercept (0.0 when ``fit_intercept == 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitNonNegativeRidge(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    int fit_intercept,
    int simplex,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_intercept);

/*!
 * \brief Fit Non-Negative L2 Logistic Regression natively in C++ on raw-margin OOF predictions.
 *
 * Minimizes ``(1/W) sum_i w_i [softplus(z_i) - y_i z_i] + (alpha/2) ||w||_2^2`` with
 * ``z_i = X_i . w + b`` subject to ``w >= 0`` (and optionally ``sum(w) == 1``).
 *
 * \param X Row-major ``n_rows * n_models`` raw-margin OOF matrix
 * \param y Length-``n_rows`` binary labels (> 0 is positive)
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (may be NULL)
 * \param n_rows Number of rows (> 0)
 * \param n_models Number of candidate models (> 0)
 * \param alpha L2 regularization strength (>= 0)
 * \param fit_intercept Non-zero to fit an unconstrained logit intercept ``b``
 * \param simplex Non-zero to constrain weights onto the probability simplex ``{w >= 0, sum(w) = 1}``
 * \param max_iter Maximum outer Newton iterations (<= 0 uses default 60; values > 60 are clamped to 60)
 * \param tol Convergence tolerance (<= 0 uses default 1e-8)
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_weights Pre-allocated length-``n_models`` output weights
 * \param[out] out_intercept Optional scalar output intercept (0.0 when ``fit_intercept == 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitNonNegativeLogistic(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    int fit_intercept,
    int simplex,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_intercept);

/*!
 * \brief Caruana et al. (2004) greedy forward ensemble selection with replacement.
 *
 * \param X Row-major ``n_rows * n_models`` OOF prediction matrix
 * \param y Length-``n_rows`` target vector
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (may be NULL)
 * \param n_rows Number of rows (> 0)
 * \param n_models Number of candidate models (> 0)
 * \param metric_kind 0 = MSE, 1 = BinaryLogloss (raw margins), 2 = NegROCAUC (1 - AUC), 3 = NegPRAUC (1 - AP)
 * \param max_steps Maximum greedy additions with replacement (<= 0 uses default 50)
 * \param init_top_k Warm-start with the top-K single models (0 disables warm-start)
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_weights Pre-allocated length-``n_models`` simplex weights
 * \param[out] out_best_loss Optional best OOF loss achieved across steps ``1..max_steps``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitCaruanaGreedy(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    int metric_kind,
    int max_steps,
    int init_top_k,
    int num_threads,
    double* out_weights,
    double* out_best_loss);

/*!
 * \brief Native C++ cross-validated alpha selection + final fit for Non-Negative Ridge / Logistic selectors.
 *
 * \param X Row-major ``(n_rows, n_models)`` OOF prediction matrix
 * \param y Length-``n_rows`` target vector
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (nullable)
 * \param fold_ids Optional length-``n_rows`` uint8 CV fold IDs (nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_models Number of candidate models (> 0)
 * \param solver_kind 0 = nn_ridge, 1 = nn_ridge_simplex, 2 = nn_logistic, 3 = nn_logistic_simplex
 * \param eval_space 0 = MSE, 1 = binary logloss on probabilities, 2 = binary logloss on raw margins
 * \param alphas Length-``num_alphas`` array of non-negative L2 regularization values
 * \param num_alphas Number of candidate alpha values (> 0)
 * \param fit_intercept Non-zero to fit an additive intercept term
 * \param max_iter Maximum solver iterations per fit
 * \param tol Convergence tolerance
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_weights Pre-allocated length-``n_models`` array receiving fitted non-negative weights
 * \param[out] out_intercept Optional output receiving fitted intercept
 * \param[out] out_best_alpha Optional output receiving selected alpha value
 * \param[out] out_cv_loss Optional output receiving best cross-validated loss
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SelectEnsembleWeightsCV(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int solver_kind,
    int eval_space,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_cv_loss);

/*!
 * \brief CUDA-accelerated Non-Negative Ridge Regression over host or CUDA device prediction matrices.
 *
 * Accepts ``X``, ``y``, and ``sample_weight`` as either CUDA device/managed pointers (zero row-sized host copies)
 * or host pointers (uploaded once). Computes the weighted means and ``M x M`` Gram matrix on GPU and solves the
 * tiny ``M x M`` constrained QP without transferring ``X`` to host.
 *
 * \param X Row-major ``(n_rows, n_models)`` prediction matrix (CUDA device or host pointer)
 * \param y Length-``n_rows`` target vector (CUDA device or host pointer)
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (CUDA device or host pointer, nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_models Number of candidate models (> 0)
 * \param alpha Non-negative L2 regularization strength
 * \param fit_intercept Non-zero to fit an additive intercept term
 * \param simplex Non-zero to constrain weights to the probability simplex (``w >= 0, sum(w) == 1``)
 * \param max_iter Maximum solver iterations (<= 0 uses default 2000)
 * \param tol Convergence tolerance (<= 0 uses default 1e-10)
 * \param device_id CUDA device ordinal (< 0 infers from device pointers or uses current device)
 * \param[out] out_weights Pre-allocated host length-``n_models`` array receiving fitted non-negative weights
 * \param[out] out_intercept Optional host pointer receiving fitted intercept (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitNonNegativeRidgeCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    int fit_intercept,
    int simplex,
    int max_iter,
    double tol,
    int device_id,
    double* out_weights,
    double* out_intercept);

/*!
 * \brief CUDA-accelerated Non-Negative L2 Logistic Regression over host or CUDA device raw-margin matrices.
 *
 * Accepts ``X``, ``y``, and ``sample_weight`` as either CUDA device/managed pointers (zero row-sized host copies)
 * or host pointers. Runs Projected Newton IRLS with GPU loss, gradient, and active-set Hessian reductions.
 *
 * \param X Row-major ``(n_rows, n_models)`` raw-margin prediction matrix (CUDA device or host pointer)
 * \param y Length-``n_rows`` binary target vector (CUDA device or host pointer)
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (CUDA device or host pointer, nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_models Number of candidate models (> 0)
 * \param alpha Non-negative L2 regularization strength
 * \param fit_intercept Non-zero to fit an additive intercept term
 * \param simplex Non-zero to constrain weights to the probability simplex (``w >= 0, sum(w) == 1``)
 * \param max_iter Maximum solver iterations (<= 0 uses default 500)
 * \param tol Convergence tolerance (<= 0 uses default 1e-8)
 * \param device_id CUDA device ordinal (< 0 infers from device pointers or uses current device)
 * \param[out] out_weights Pre-allocated host length-``n_models`` array receiving fitted non-negative weights
 * \param[out] out_intercept Optional host pointer receiving fitted intercept (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitNonNegativeLogisticCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    double alpha,
    int fit_intercept,
    int simplex,
    int max_iter,
    double tol,
    int device_id,
    double* out_weights,
    double* out_intercept);

/*!
 * \brief CUDA-accelerated Caruana et al. (2004) greedy forward ensemble selection with replacement.
 *
 * Accepts ``X``, ``y``, and ``sample_weight`` as either CUDA device/managed pointers (zero row-sized host copies)
 * or host pointers. Uses a single-pass GPU residual Gram matrix for MSE, fused GPU reductions for binary logloss,
 * and exact tie-aware CUB radix sort + prefix scan for ROC-AUC and PR-AUC.
 *
 * \param X Row-major ``(n_rows, n_models)`` prediction matrix (CUDA device or host pointer)
 * \param y Length-``n_rows`` target vector (CUDA device or host pointer)
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (CUDA device or host pointer, nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_models Number of candidate models (> 0)
 * \param metric_kind 0 = MSE, 1 = BinaryLogloss (raw margins), 2 = NegROCAUC (1 - AUC), 3 = NegPRAUC (1 - AP)
 * \param max_steps Maximum greedy additions with replacement (<= 0 uses default 50)
 * \param init_top_k Warm-start with the top-K single models (0 disables warm-start)
 * \param device_id CUDA device ordinal (< 0 infers from device pointers or uses current device)
 * \param[out] out_weights Pre-allocated host length-``n_models`` simplex weights
 * \param[out] out_best_loss Optional host pointer receiving best OOF loss achieved (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitCaruanaGreedyCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    int metric_kind,
    int max_steps,
    int init_top_k,
    int device_id,
    double* out_weights,
    double* out_best_loss);

/*!
 * \brief CUDA-accelerated cross-validated alpha selection + final fit for Non-Negative Ridge / Logistic selectors.
 *
 * Accepts ``X``, ``y``, ``sample_weight``, and ``fold_ids`` as either CUDA device/managed pointers (zero row-sized
 * host copies) or host pointers.
 *
 * \param X Row-major ``(n_rows, n_models)`` OOF prediction matrix (CUDA device or host pointer)
 * \param y Length-``n_rows`` target vector (CUDA device or host pointer)
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (CUDA device or host pointer, nullable)
 * \param fold_ids Optional length-``n_rows`` uint8 CV fold IDs (CUDA device or host pointer, nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_models Number of candidate models (> 0)
 * \param solver_kind 0 = nn_ridge, 1 = nn_ridge_simplex, 2 = nn_logistic, 3 = nn_logistic_simplex
 * \param eval_space 0 = MSE, 1 = binary logloss on probabilities, 2 = binary logloss on raw margins
 * \param alphas Host length-``num_alphas`` array of non-negative L2 regularization values
 * \param num_alphas Number of candidate alpha values (> 0)
 * \param fit_intercept Non-zero to fit an additive intercept term
 * \param max_iter Maximum solver iterations per fit
 * \param tol Convergence tolerance
 * \param device_id CUDA device ordinal (< 0 infers from device pointers or uses current device)
 * \param[out] out_weights Pre-allocated host length-``n_models`` array receiving fitted non-negative weights
 * \param[out] out_intercept Optional host pointer receiving fitted intercept (nullable)
 * \param[out] out_best_alpha Optional host pointer receiving selected alpha value (nullable)
 * \param[out] out_cv_loss Optional host pointer receiving best cross-validated loss (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SelectEnsembleWeightsCVCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int solver_kind,
    int eval_space,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int max_iter,
    double tol,
    int device_id,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_cv_loss);

/*!
 * \brief Native OpenMP C++ CV multiclass softmax ensemble selector over (n_rows, n_models, n_classes) logits.
 */
FALCATA_C_EXPORT int FLC_SelectMulticlassEnsembleWeightsCV(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int simplex,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss);

/*!
 * \brief Native OpenMP C++ CV-gated multiclass temperature scaling over (n_rows, n_classes) logits.
 *
 * Fits scalar temperature ``T`` in ``[min_temperature, max_temperature]`` such that calibrated logits
 * are ``z_cal = z / T``. Only activates (``*out_applied = 1``) when ``fold_ids`` provides at least
 * two usable CV folds and CV logloss strictly improves over ``T = 1.0`` by at least ``min_rel_improve``
 * relative; otherwise returns ``T = 1.0`` and ``*out_applied = 0``.
 *
 * \param logits           Row-major float64 logits of shape ``(n_rows, n_classes)``
 * \param y                Class labels in ``{0, ..., n_classes - 1}`` of length ``n_rows``
 * \param sample_weight    Optional non-negative sample weights of length ``n_rows`` (may be nullptr)
 * \param fold_ids         Optional uint8 CV fold IDs of length ``n_rows`` (may be nullptr)
 * \param n_rows           Number of rows (>= 1)
 * \param n_classes        Number of classes (>= 2)
 * \param min_temperature  Lower temperature bound (<= 0 defaults to 0.25)
 * \param max_temperature  Upper temperature bound (<= 0 defaults to 4.0)
 * \param min_rel_improve  Minimum relative CV logloss reduction required to activate (< 0 defaults to 1e-4)
 * \param max_iter         Maximum Newton iterations (<= 0 defaults to 50)
 * \param tol              Convergence tolerance (<= 0 defaults to 1e-8)
 * \param num_threads      Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_temperature  Fitted scalar temperature ``T`` (1.0 when not applied)
 * \param[out] out_raw_cv_loss  Optional (may be nullptr) uncalibrated CV logloss at ``T = 1.0``
 * \param[out] out_cal_cv_loss  Optional (may be nullptr) calibrated CV logloss achieved by temperature scaling
 * \param[out] out_applied      Optional (may be nullptr) 1 if calibration passed the CV gate, 0 otherwise
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitMulticlassTemperatureCV(
    const double* logits,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_classes,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int num_threads,
    double* out_temperature,
    double* out_raw_cv_loss,
    double* out_cal_cv_loss,
    int* out_applied);

/*!
 * \brief Select multiclass softmax ensemble weights with optional CV-gated post-hoc temperature calibration.
 *
 * When ``calibrate_temperature != 0`` and ``fold_ids`` defines at least two usable folds, evaluates
 * out-of-fold ensemble logits from per-fold selector weights at the selected ``alpha`` and runs
 * ``FLC_FitMulticlassTemperatureCV`` (up to 50 1-D Newton iterations) across the same fold partition.
 * If CV logloss improves by at least ``min_rel_improve``, divides ``out_weights`` and
 * ``out_class_intercepts`` by the fitted temperature ``T`` in place (note: simplex weights then sum
 * to ``1 / T``).
 *
 * \param X                      Row-major float64 OOF logits of shape ``(n_rows, n_models, n_classes)``
 * \param y                      Class labels in ``{0, ..., n_classes - 1}`` of length ``n_rows``
 * \param sample_weight          Optional non-negative sample weights of length ``n_rows`` (may be nullptr)
 * \param fold_ids               Optional uint8 CV fold IDs of length ``n_rows`` (may be nullptr)
 * \param n_rows                 Number of rows (>= 1)
 * \param n_models               Number of candidate models (>= 1)
 * \param n_classes              Number of classes (>= 2)
 * \param simplex                Non-zero to constrain uncalibrated weights to the probability simplex
 * \param alphas                 Array of L2 regularization strengths (>= 0) of length ``num_alphas``
 * \param num_alphas             Number of entries in ``alphas`` (>= 1)
 * \param fit_intercept          Non-zero to fit centered per-class intercepts
 * \param calibrate_temperature  Non-zero to run CV-gated nested temperature calibration
 * \param min_temperature        Lower temperature bound (<= 0 defaults to 0.25)
 * \param max_temperature        Upper temperature bound (<= 0 defaults to 4.0)
 * \param min_rel_improve        Minimum relative CV logloss reduction (< 0 defaults to 1e-4)
 * \param max_iter               Maximum optimizer iterations (<= 0 defaults to 200)
 * \param tol                    Convergence tolerance (<= 0 defaults to 1e-8)
 * \param num_threads            Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_weights           Output model weights of length ``n_models``
 * \param[out] out_class_intercepts  Optional (may be nullptr) per-class intercepts of length ``n_classes``
 * \param[out] out_best_alpha        Optional (may be nullptr) selected L2 regularization strength
 * \param[out] out_cv_loss           Optional (may be nullptr) CV multiclass logloss (post-calibration if applied)
 * \param[out] out_temperature       Optional (may be nullptr) fitted temperature ``T`` (1.0 if not applied)
 * \param[out] out_temp_applied      Optional (may be nullptr) 1 if temperature scaling activated, 0 otherwise
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SelectMulticlassEnsembleWeightsCVCalibrated(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int simplex,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int calibrate_temperature,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int num_threads,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_temperature,
    int* out_temp_applied);

/*!
 * \brief ``FLC_SelectMulticlassEnsembleWeightsCVCalibrated`` that can also select for the class shares of forests.
 *
 * The raw outputs of a multiclass random forest, averaged over its iterations, are class shares. If all members are
 * such forests, two formulas can turn the blended shares into probabilities. With ``forest_shares != 0`` both are
 * fitted and compared on the held-out folds, and the outputs describe the better one:
 * - ``*out_class_shares == 0``: ``softmax(out_class_intercepts + sum_m out_weights[m] * X[:, m, :])``. Merge the members
 *   with ``forest_shares_as_margins=1`` of ``FLC_EnsembleMergeBoostersWithClassInterceptsEx`` (or
 *   ``multiclass_softmax_output=1`` of ``FLC_EnsembleMergeBoostersWithClassInterceptsEx2`` when any member uses
 *   ``objective=multiclassova``).
 * - ``*out_class_shares == 1``: ``out_class_intercepts + sum_m out_weights[m] * X[:, m, :]``, clipped at 0 and divided
 *   by its sum over the classes. The weights sum to 1, the intercepts are not negative, and there is no temperature.
 *   Merge the members with ``forest_shares_as_margins=0``.
 *
 * Softmax is only used if its CV log loss is lower by more than ``min_rel_softmax_gain``, relative to that of the class
 * shares. Without two folds with positive weight the class shares are used, because nothing can be compared out of fold.
 *
 * \param X                      Row-major float64 OOF raw outputs of shape ``(n_rows, n_models, n_classes)``
 * \param y                      Class labels in ``{0, ..., n_classes - 1}`` of length ``n_rows``
 * \param sample_weight          Optional non-negative sample weights of length ``n_rows`` (may be nullptr)
 * \param fold_ids               Optional uint8 CV fold IDs of length ``n_rows`` (may be nullptr)
 * \param n_rows                 Number of rows (>= 1)
 * \param n_models               Number of candidate models (>= 1)
 * \param n_classes              Number of classes (>= 2)
 * \param simplex                Non-zero to constrain the uncalibrated weights of the softmax to sum to 1
 * \param alphas                 L2 regularization strengths (>= 0) towards equal weights, tried for both formulas
 * \param num_alphas             Number of entries in ``alphas`` (>= 1)
 * \param fit_intercept          Non-zero to fit per-class intercepts (centered for the softmax, >= 0 for the class shares)
 * \param calibrate_temperature  Non-zero to run CV-gated nested temperature calibration for the softmax
 * \param min_temperature        Lower temperature bound (<= 0 defaults to 0.25)
 * \param max_temperature        Upper temperature bound (<= 0 defaults to 4.0)
 * \param min_rel_improve        Minimum relative CV logloss reduction by the temperature (< 0 defaults to 1e-4)
 * \param max_iter               Maximum optimizer iterations (<= 0 defaults to 200)
 * \param tol                    Convergence tolerance (<= 0 defaults to 1e-8)
 * \param num_threads            Number of OpenMP threads (<= 0 uses default)
 * \param forest_shares          0: always softmax, like the function without ``Ex``. 1: see above
 * \param min_rel_softmax_gain   Minimum relative advantage of the softmax, in [0, 1) (< 0 defaults to 0.005)
 * \param[out] out_weights           Output model weights of length ``n_models``
 * \param[out] out_class_intercepts  Optional (may be nullptr) per-class intercepts of length ``n_classes``
 * \param[out] out_best_alpha        Optional (may be nullptr) selected L2 regularization strength
 * \param[out] out_cv_loss           Optional (may be nullptr) CV multiclass logloss of the returned formula
 * \param[out] out_temperature       Optional (may be nullptr) fitted temperature ``T`` (1.0 if not applied)
 * \param[out] out_temp_applied      Optional (may be nullptr) 1 if temperature scaling activated, 0 otherwise
 * \param[out] out_class_shares      Optional (may be nullptr if ``forest_shares == 0``) 1: class shares, 0: softmax
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SelectMulticlassEnsembleWeightsCVCalibratedEx(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int simplex,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int calibrate_temperature,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int num_threads,
    int forest_shares,
    double min_rel_softmax_gain,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_temperature,
    int* out_temp_applied,
    int* out_class_shares);

/*!
 * \brief CUDA-accelerated CV-gated multiclass temperature scaling over ``(n_rows, n_classes)`` logits.
 *
 * Accepts ``logits``, ``y``, ``sample_weight``, and ``fold_ids`` as either CUDA device/managed pointers (zero
 * row-sized host copies) or host pointers.
 *
 * \param logits Row-major ``(n_rows, n_classes)`` raw logit matrix (CUDA device or host pointer)
 * \param y Length-``n_rows`` integer class labels in ``[0, n_classes)`` (CUDA device or host pointer)
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (CUDA device or host pointer, nullable)
 * \param fold_ids Optional length-``n_rows`` uint8 CV fold IDs (CUDA device or host pointer, nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_classes Number of classes (>= 2)
 * \param min_temperature Lower temperature bound (> 0; <= 0 defaults to 0.25)
 * \param max_temperature Upper temperature bound (>= min_temperature; <= 0 defaults to 4.0)
 * \param min_rel_improve Minimum relative CV logloss improvement to activate (< 0 defaults to 1e-4)
 * \param max_iter Maximum 1-D Newton iterations (<= 0 defaults to 50)
 * \param tol Convergence tolerance (<= 0 defaults to 1e-8)
 * \param device_id CUDA device ordinal (< 0 infers from device pointers or uses current device)
 * \param[out] out_temperature Host pointer receiving fitted temperature ``T`` (1.0 if not applied)
 * \param[out] out_raw_cv_loss Optional host pointer receiving uncalibrated CV logloss (nullable)
 * \param[out] out_cal_cv_loss Optional host pointer receiving calibrated CV logloss (nullable)
 * \param[out] out_applied Optional host pointer receiving 1 if applied, 0 otherwise (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitMulticlassTemperatureCVCUDA(
    const double* logits,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_classes,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int device_id,
    double* out_temperature,
    double* out_raw_cv_loss,
    double* out_cal_cv_loss,
    int* out_applied);

/*!
 * \brief CUDA-accelerated multiclass ensemble weight selector with optional temperature calibration and forest shares.
 *
 * CUDA counterpart to ``FLC_SelectMulticlassEnsembleWeightsCVCalibratedEx``. Accepts ``X``, ``y``,
 * ``sample_weight``, and ``fold_ids`` as either CUDA device/managed pointers (zero row-sized host copies) or
 * host pointers.
 *
 * \param X Row-major ``(n_rows, n_models, n_classes)`` OOF logit/share tensor (CUDA device or host pointer)
 * \param y Length-``n_rows`` integer class labels in ``[0, n_classes)`` (CUDA device or host pointer)
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (CUDA device or host pointer, nullable)
 * \param fold_ids Optional length-``n_rows`` uint8 CV fold IDs (CUDA device or host pointer, nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_models Number of candidate models (> 0)
 * \param n_classes Number of classes (>= 2)
 * \param simplex Non-zero to constrain softmax weights to the probability simplex
 * \param alphas Host length-``num_alphas`` array of non-negative L2 regularization values
 * \param num_alphas Number of candidate alpha values (> 0)
 * \param fit_intercept Non-zero to fit per-class intercepts
 * \param calibrate_temperature Non-zero to run nested CV temperature calibration on the blended OOF logits
 * \param min_temperature Lower temperature bound (<= 0 defaults to 0.25)
 * \param max_temperature Upper temperature bound (<= 0 defaults to 4.0)
 * \param min_rel_improve Minimum relative CV logloss improvement for temperature scaling (< 0 defaults to 1e-4)
 * \param max_iter Maximum optimizer iterations (<= 0 defaults to 200)
 * \param tol Convergence tolerance (<= 0 defaults to 1e-8)
 * \param forest_shares 0: always softmax; 1: compare forest class-share normalization vs softmax out-of-fold
 * \param min_rel_softmax_gain Minimum relative advantage of softmax over class shares in [0, 1) (< 0 defaults to 0.005)
 * \param device_id CUDA device ordinal (< 0 infers from device pointers or uses current device)
 * \param[out] out_weights Pre-allocated host length-``n_models`` output model weights
 * \param[out] out_class_intercepts Optional host length-``n_classes`` per-class intercepts (nullable)
 * \param[out] out_best_alpha Optional host pointer receiving selected L2 regularization strength (nullable)
 * \param[out] out_cv_loss Optional host pointer receiving CV multiclass logloss (nullable)
 * \param[out] out_temperature Optional host pointer receiving fitted temperature ``T`` (nullable)
 * \param[out] out_temp_applied Optional host pointer receiving 1 if temperature scaling activated (nullable)
 * \param[out] out_class_shares Optional host pointer receiving 1 for class shares, 0 for softmax (required if ``forest_shares != 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA(
    const double* X,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int simplex,
    const double* alphas,
    int num_alphas,
    int fit_intercept,
    int calibrate_temperature,
    double min_temperature,
    double max_temperature,
    double min_rel_improve,
    int max_iter,
    double tol,
    int forest_shares,
    double min_rel_softmax_gain,
    int device_id,
    double* out_weights,
    double* out_class_intercepts,
    double* out_best_alpha,
    double* out_cv_loss,
    double* out_temperature,
    int* out_temp_applied,
    int* out_class_shares);

/*!
 * \brief Merge K single-output or multiclass GBDT boosters into ONE native Booster with optional per-class bias.
 */
FALCATA_C_EXPORT int FLC_EnsembleMergeBoostersWithClassIntercepts(
    const BoosterHandle* member_handles,
    int num_members,
    const double* weights,
    const int* num_iterations,
    int strided_members,
    const double* class_intercepts,
    int num_class_intercepts,
    BoosterHandle* out_booster);

/*!
 * \brief ``FLC_EnsembleMergeBoostersWithClassIntercepts`` that can combine multiclass forests with other members.
 *
 * The leaves of a multiclass random forest hold class shares, and its prediction normalizes them instead of using a
 * softmax. By default such a member can only be merged with other forests. With ``forest_shares_as_margins != 0`` the
 * averaged shares are inputs of the softmax like the raw scores of the other members, so the merged model predicts
 * ``softmax(class_intercepts + sum_k weights[k] * raw_k)``. This also holds if all members are forests.
 *
 * \param member_handles       ``[num_members]`` Boosters with the same features and classes, and with
 *                             ``objective=multiclass`` if ``forest_shares_as_margins != 0``
 * \param num_members          Number of members, at least 1
 * \param weights              ``[num_members]`` finite weights, or NULL for ``1 / num_members``. Members with weight 0
 *                             add no trees
 * \param num_iterations       ``[num_members]`` iterations to use of each member (``<= 0``: all), or NULL for all
 * \param strided_members      0: add the raw scores. 1: one output per member, without intercepts and only with
 *                             ``forest_shares_as_margins == 0``
 * \param class_intercepts     ``[num_class_intercepts]`` finite values to add to the raw score of each class, or NULL
 * \param num_class_intercepts Number of classes, or 0 without intercepts
 * \param forest_shares_as_margins 0: refuse to merge forests with other members. 1: see above
 * \param[out] out_booster     New Booster, to be freed with ``FLC_BoosterFree``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleMergeBoostersWithClassInterceptsEx(
    const BoosterHandle* member_handles,
    int num_members,
    const double* weights,
    const int* num_iterations,
    int strided_members,
    const double* class_intercepts,
    int num_class_intercepts,
    int forest_shares_as_margins,
    BoosterHandle* out_booster);

/*!
 * \brief ``FLC_EnsembleMergeBoostersWithClassInterceptsEx`` that can also emit a softmax over ``multiclassova``
 *        and mixed multiclass members.
 *
 * When ``multiclass_softmax_output != 0``, every member must have ``objective=multiclass`` (softmax or random-forest
 * ``class_share``) or ``objective=multiclassova`` (with any ``sigmoid``) and the same ``num_class``. The merged model
 * adds the weighted raw margins (and averaged forest shares) plus ``class_intercepts`` and stores
 * ``objective=multiclass num_class:<C>``, so prediction applies ``softmax(class_intercepts + sum_k weights[k] * raw_k)``
 * rather than independent per-class sigmoids or share normalization.
 *
 * \param member_handles             ``[num_members]`` Boosters with the same features and classes
 * \param num_members                Number of members, at least 1
 * \param weights                    ``[num_members]`` finite weights, or NULL for ``1 / num_members``. Members with
 *                                   weight 0 add no trees
 * \param num_iterations             ``[num_members]`` iterations to use of each member (``<= 0``: all), or NULL for all
 * \param strided_members            0: add the raw scores. 1: one output per member (requires
 *                                   ``forest_shares_as_margins == 0`` and ``multiclass_softmax_output == 0``)
 * \param class_intercepts           ``[num_class_intercepts]`` finite values to add to the raw score of each class, or NULL
 * \param num_class_intercepts       Number of classes, or 0 without intercepts
 * \param forest_shares_as_margins   0: default. 1: treat ``multiclass`` forest shares as softmax margins
 * \param multiclass_softmax_output  0: keep members' objective. 1: accept ``multiclass`` and ``multiclassova`` members
 *                                   in any mix and emit ``objective=multiclass`` (softmax)
 * \param[out] out_booster           New Booster, to be freed with ``FLC_BoosterFree``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleMergeBoostersWithClassInterceptsEx2(
    const BoosterHandle* member_handles,
    int num_members,
    const double* weights,
    const int* num_iterations,
    int strided_members,
    const double* class_intercepts,
    int num_class_intercepts,
    int forest_shares_as_margins,
    int multiclass_softmax_output,
    BoosterHandle* out_booster);

/*!
 * \brief Exact O(N log N) decision threshold optimizer for binary scores or probabilities.
 *
 * \param scores Length-``n_rows`` finite scores or probabilities
 * \param y Length-``n_rows`` binary labels (> 0 treated as positive)
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (nullable)
 * \param n_rows Number of rows (> 0)
 * \param metric_kind 0 = F1, 1 = F-beta, 2 = Youden-J (TPR - FPR), 3 = MCC
 * \param beta Positive beta parameter (used when ``metric_kind == 1``)
 * \param[out] out_threshold Output receiving optimal decision threshold
 * \param[out] out_best_score Optional output receiving optimal metric score
 * \param[out] out_precision Optional output receiving precision at ``*out_threshold``
 * \param[out] out_recall Optional output receiving recall at ``*out_threshold``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_OptimizeBinaryThreshold(
    const double* scores,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int metric_kind,
    double beta,
    double* out_threshold,
    double* out_best_score,
    double* out_precision,
    double* out_recall);

/*!
 * \brief Single-launch native C++ ensemble meta-selection, binary threshold optimization, and pruned Booster merge.
 *
 * Fits ensemble weights on the ``(n_rows, n_families)`` raw-margin OOF matrix, optionally optimizes the
 * binary decision threshold on calibrated OOF predictions, and (when ``member_handles != nullptr`` and the
 * selector operates in raw/additive space) compiles surviving non-zero-weight boosters into ONE pruned
 * native ``BoosterHandle`` with OpenMP-parallel tree cloning.
 *
 * \param oof_raw Row-major ``(n_rows, n_families)`` raw-margin OOF matrix
 * \param y Length-``n_rows`` target vector
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (nullable)
 * \param fold_ids Optional length-``n_rows`` uint8 CV fold IDs for alpha selection and nested-CV
 *                 ranking blend evaluation/bagging (methods 13..15 require >= 2 positive-weight folds
 *                 with both classes in each complement, falling back to full-OOF otherwise; nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_families Number of candidate families (> 0)
 * \param is_binary Non-zero for binary classification, 0 for regression
 * \param sigmoid Binary sigmoid scaling factor (> 0; defaults to 1.0)
 * \param method_kind 0=best, 1=mean, 2=prob_mean, 3=top_k, 4=caruana, 5=caruana_auc, 6=caruana_pr_auc,
 *                    7=nn_ridge, 8=nn_ridge_simplex, 9=nn_logistic, 10=nn_logistic_simplex,
 *                    11=caruana_pr_auc_calibrated, 12=caruana_auc_calibrated, 13=pr_auc_blend, 14=auc_blend,
 *                    15=roc_auc_optimal, 16=rank_mean
 * \param alphas Optional length-``num_alphas`` regularization grid (nullable for default grid)
 * \param num_alphas Number of alpha candidates (0 uses default grid)
 * \param top_k Number of top families for ``method_kind == 3``
 * \param caruana_steps Greedy selection steps for ``method_kind`` in ``[4, 6]`` and ``[11, 15]``
 * \param fit_intercept Non-zero to fit an additive intercept term
 * \param threshold_metric -1=skip, 0=F1, 1=F-beta, 2=Youden-J, 3=MCC (binary non-rank methods only; skipped for ``method_kind == 16``)
 * \param threshold_beta Positive beta parameter for F-beta threshold optimization
 * \param member_handles Optional length-``num_members`` array of trained Booster handles to merge
 * \param member_family_ids Optional length-``num_members`` family index ``[0, n_families)`` per member
 * \param member_num_iterations Optional length-``num_members`` tree caps (<= 0 uses all trees; nullable)
 * \param num_members Number of trained member boosters (0 skips merge)
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_weights Pre-allocated length-``n_families`` array receiving fitted family weights
 * \param[out] out_intercept Optional output receiving fitted intercept
 * \param[out] out_best_alpha Optional output receiving selected alpha (NaN if non-CV method)
 * \param[out] out_oof_loss Optional output receiving combined OOF metric (RMSE, binary logloss, or ``1 - ROC-AUC`` for ``rank_mean``)
 * \param[out] out_pred_space Optional output: 0=raw (additive margin/regression), 1=prob (probability space), 2=rank (rank-normalized diagnostic space)
 * \param[out] out_threshold_stats Optional 4-double buffer ``[threshold, score, precision, recall]`` (filled with NaN when ``method_kind == 16``)
 * \param[out] out_merged_booster Optional output merged Booster handle (set to nullptr when not raw space)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleSelectAndMerge(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_families,
    int is_binary,
    double sigmoid,
    int method_kind,
    const double* alphas,
    int num_alphas,
    int top_k,
    int caruana_steps,
    int fit_intercept,
    int threshold_metric,
    double threshold_beta,
    const BoosterHandle* member_handles,
    const int* member_family_ids,
    const int* member_num_iterations,
    int num_members,
    int num_threads,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_oof_loss,
    int* out_pred_space,
    double* out_threshold_stats,
    BoosterHandle* out_merged_booster);

/*!
 * \brief ``FLC_EnsembleSelectAndMerge`` with a choice of hard or soft binary labels.
 *
 * With ``soft_labels != 0``, ``y`` holds probabilities in ``[0, 1]`` and the loss is the cross-entropy against them.
 * This needs ``is_binary != 0`` and ``sigmoid == 1``, and refuses what needs two classes: ``method_kind`` 5, 6 and
 * 11..16, and ``threshold_metric >= 0``.
 *
 * \param oof_raw Row-major ``(n_rows, n_families)`` raw-margin OOF matrix
 * \param y Length-``n_rows`` target vector
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (nullable)
 * \param fold_ids Optional length-``n_rows`` uint8 CV fold IDs for alpha selection and nested-CV
 *                 ranking blend evaluation/bagging (methods 13..15 require >= 2 positive-weight folds
 *                 with both classes in each complement, falling back to full-OOF otherwise; nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_families Number of candidate families (> 0)
 * \param is_binary Non-zero for binary classification, 0 for regression
 * \param sigmoid Binary sigmoid scaling factor (> 0; defaults to 1.0)
 * \param method_kind 0=best, 1=mean, 2=prob_mean, 3=top_k, 4=caruana, 5=caruana_auc, 6=caruana_pr_auc,
 *                    7=nn_ridge, 8=nn_ridge_simplex, 9=nn_logistic, 10=nn_logistic_simplex,
 *                    11=caruana_pr_auc_calibrated, 12=caruana_auc_calibrated, 13=pr_auc_blend, 14=auc_blend,
 *                    15=roc_auc_optimal, 16=rank_mean
 * \param alphas Optional length-``num_alphas`` regularization grid (nullable for default grid)
 * \param num_alphas Number of alpha candidates (0 uses default grid)
 * \param top_k Number of top families for ``method_kind == 3``
 * \param caruana_steps Greedy selection steps for ``method_kind`` in ``[4, 6]`` and ``[11, 15]``
 * \param fit_intercept Non-zero to fit an additive intercept term
 * \param threshold_metric -1=skip, 0=F1, 1=F-beta, 2=Youden-J, 3=MCC (binary non-rank methods only; skipped for ``method_kind == 16``)
 * \param threshold_beta Positive beta parameter for F-beta threshold optimization
 * \param member_handles Optional length-``num_members`` array of trained Booster handles to merge
 * \param member_family_ids Optional length-``num_members`` family index ``[0, n_families)`` per member
 * \param member_num_iterations Optional length-``num_members`` tree caps (<= 0 uses all trees; nullable)
 * \param num_members Number of trained member boosters (0 skips merge)
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param soft_labels 0: a label > 0 is the positive class; non-zero: labels are probabilities in [0, 1]
 * \param[out] out_weights Pre-allocated length-``n_families`` array receiving fitted family weights
 * \param[out] out_intercept Optional output receiving fitted intercept
 * \param[out] out_best_alpha Optional output receiving selected alpha (NaN if non-CV method)
 * \param[out] out_oof_loss Optional output receiving combined OOF metric (RMSE, binary logloss, or ``1 - ROC-AUC`` for ``rank_mean``)
 * \param[out] out_pred_space Optional output: 0=raw (additive margin/regression), 1=prob (probability space), 2=rank (rank-normalized diagnostic space)
 * \param[out] out_threshold_stats Optional 4-double buffer ``[threshold, score, precision, recall]`` (filled with NaN when ``method_kind == 16``)
 * \param[out] out_merged_booster Optional output merged Booster handle (set to nullptr when not raw space)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleSelectAndMergeEx(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_families,
    int is_binary,
    double sigmoid,
    int method_kind,
    const double* alphas,
    int num_alphas,
    int top_k,
    int caruana_steps,
    int fit_intercept,
    int threshold_metric,
    double threshold_beta,
    const BoosterHandle* member_handles,
    const int* member_family_ids,
    const int* member_num_iterations,
    int num_members,
    int num_threads,
    int soft_labels,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_oof_loss,
    int* out_pred_space,
    double* out_threshold_stats,
    BoosterHandle* out_merged_booster);

/*!
 * \brief Extended ``FLC_EnsembleSelectAndMergeEx`` with switches for the regression extrapolation guard
 *        and non-finite prediction handling.
 * \param oof_raw Row-major ``(n_rows, n_families)`` raw-margin OOF matrix
 * \param y Length-``n_rows`` target vector
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (nullable)
 * \param fold_ids Optional length-``n_rows`` uint8 CV fold IDs (nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_families Number of candidate families (> 0)
 * \param is_binary Non-zero for binary classification, 0 for regression
 * \param sigmoid Binary sigmoid scaling factor (> 0; defaults to 1.0)
 * \param method_kind 0=best, 1=mean, 2=prob_mean, 3=top_k, 4=caruana, 5=caruana_auc, 6=caruana_pr_auc,
 *                    7=nn_ridge, 8=nn_ridge_simplex, 9=nn_logistic, 10=nn_logistic_simplex,
 *                    11=caruana_pr_auc_calibrated, 12=caruana_auc_calibrated, 13=pr_auc_blend, 14=auc_blend,
 *                    15=roc_auc_optimal, 16=rank_mean
 * \param alphas Optional length-``num_alphas`` regularization grid (nullable for default grid)
 * \param num_alphas Number of alpha candidates (0 uses default grid)
 * \param top_k Number of top families for ``method_kind == 3``
 * \param caruana_steps Greedy selection steps for ``method_kind`` in ``[4, 6]`` and ``[11, 15]``
 * \param fit_intercept Non-zero to fit an additive intercept term
 * \param threshold_metric -1=skip, 0=F1, 1=F-beta, 2=Youden-J, 3=MCC (binary non-rank methods only; skipped for ``method_kind == 16``)
 * \param threshold_beta Positive beta parameter for F-beta threshold optimization
 * \param member_handles Optional length-``num_members`` array of trained Booster handles to merge
 * \param member_family_ids Optional length-``num_members`` family index ``[0, n_families)`` per member
 * \param member_num_iterations Optional length-``num_members`` tree caps (<= 0 uses all trees; nullable)
 * \param num_members Number of trained member boosters (0 skips merge)
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param soft_labels 0: a label > 0 is the positive class; non-zero: labels are probabilities in [0, 1]
 * \param regression_guard Non-zero (matches ``FLC_EnsembleSelectAndMergeEx``): in regression, every method
 *                         other than ``mean`` drops candidates whose positive-weight predictions leave
 *                         ``[y_min - 1.5 * span, y_max + 1.5 * span]`` (including non-finite predictions)
 *                         whenever at least one candidate remains inside. Zero disables the guard so every
 *                         candidate participates.
 * \param allow_non_finite Zero (matches ``FLC_EnsembleSelectAndMergeEx``): every OOF prediction must be finite.
 *                         Non-zero: allows NaN or infinite OOF predictions where a method can still produce
 *                         weights (``mean``, ``prob_mean``, and ``rank_mean`` return uniform weights even with
 *                         NaN or infinite losses; ``best`` fails if any candidate has a NaN loss or if the
 *                         winning loss is non-finite, even when another candidate is finite; ``top_k`` sorts
 *                         NaN losses last and fails only when selecting fewer than all remaining candidates
 *                         and a selected candidate's loss is non-finite—when ``top_k`` selects all remaining
 *                         candidates, it returns uniform weights and ``out_oof_loss`` may be NaN or infinite;
 *                         binary ``nn_ridge`` / ``nn_ridge_simplex`` map infinite margins to probabilities
 *                         0 and 1; if threshold optimization is requested and combined OOF probabilities are
 *                         non-finite, ``out_threshold_stats`` is filled with NaN). ``y`` and ``sample_weight``
 *                         must still be finite.
 * \param[out] out_weights Pre-allocated length-``n_families`` array receiving fitted family weights
 * \param[out] out_intercept Optional output receiving fitted intercept
 * \param[out] out_best_alpha Optional output receiving selected alpha (NaN if non-CV method)
 * \param[out] out_oof_loss Optional output receiving combined OOF metric (RMSE, binary logloss, or ``1 - ROC-AUC`` for ``rank_mean``)
 * \param[out] out_pred_space Optional output: 0=raw (additive margin/regression), 1=prob (probability space), 2=rank (rank-normalized diagnostic space)
 * \param[out] out_threshold_stats Optional 4-double buffer ``[threshold, score, precision, recall]`` (filled with NaN when ``method_kind == 16``)
 * \param[out] out_merged_booster Optional output merged Booster handle (set to nullptr when not raw space)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleSelectAndMergeEx2(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_families,
    int is_binary,
    double sigmoid,
    int method_kind,
    const double* alphas,
    int num_alphas,
    int top_k,
    int caruana_steps,
    int fit_intercept,
    int threshold_metric,
    double threshold_beta,
    const BoosterHandle* member_handles,
    const int* member_family_ids,
    const int* member_num_iterations,
    int num_members,
    int num_threads,
    int soft_labels,
    int regression_guard,
    int allow_non_finite,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_oof_loss,
    int* out_pred_space,
    double* out_threshold_stats,
    BoosterHandle* out_merged_booster);

/*!
 * \brief CUDA-accelerated single-launch ensemble weight selection, threshold optimization, and Booster compilation.
 *
 * CUDA counterpart to ``FLC_EnsembleSelectAndMergeEx2`` supporting all 17 selector methods (``0..16``).
 * Accepts ``oof_raw``, ``y``, ``sample_weight``, and ``fold_ids`` as either CUDA device/managed pointers (zero
 * row-sized host copies for standard identity-link models) or host pointers.
 *
 * \param oof_raw Row-major ``(n_rows, n_families)`` OOF predictions (CUDA device or host pointer)
 * \param y Length-``n_rows`` target vector (CUDA device or host pointer)
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (CUDA device or host pointer, nullable)
 * \param fold_ids Optional length-``n_rows`` uint8 CV fold IDs (CUDA device or host pointer, nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_families Number of candidate families (> 0)
 * \param is_binary Non-zero for binary classification, 0 for regression
 * \param sigmoid Positive logit scale factor for binary tasks (1.0 default)
 * \param method_kind Selector method index ``0..16`` (same encoding as ``FLC_EnsembleSelectAndMergeEx2``)
 * \param alphas Optional host length-``num_alphas`` L2 regularization grid (nullable for defaults)
 * \param num_alphas Length of ``alphas`` (0 for defaults)
 * \param top_k Number of top families for ``method_kind == 3`` (<= 0 defaults to 5)
 * \param caruana_steps Greedy steps for Caruana methods (<= 0 defaults to 50)
 * \param fit_intercept Non-zero to fit an additive intercept term
 * \param threshold_metric Binary threshold metric (0=F1, 1=Fbeta, 2=YoudenJ, 3=MCC; < 0 disables)
 * \param threshold_beta Positive beta parameter when ``threshold_metric == 1``
 * \param member_handles Optional host length-``num_members`` Booster handles to merge (nullable)
 * \param member_family_ids Optional host length-``num_members`` family IDs for each member (nullable)
 * \param member_num_iterations Optional host length-``num_members`` iteration caps per member (nullable)
 * \param num_members Number of member boosters (0 for no merge)
 * \param soft_labels Non-zero when ``y`` holds binary probabilities in ``[0, 1]``
 * \param regression_guard Non-zero to enable regression OOF extrapolation guard
 * \param allow_non_finite Non-zero to permit non-finite OOF predictions for tolerant methods
 * \param device_id CUDA device ordinal (< 0 infers from device pointers or uses current device)
 * \param[out] out_weights Pre-allocated host length-``n_families`` array receiving fitted family weights
 * \param[out] out_intercept Optional host pointer receiving fitted intercept (nullable)
 * \param[out] out_best_alpha Optional host pointer receiving selected alpha (nullable)
 * \param[out] out_oof_loss Optional host pointer receiving combined OOF metric (nullable)
 * \param[out] out_pred_space Optional host pointer receiving 0=raw, 1=prob, 2=rank (nullable)
 * \param[out] out_threshold_stats Optional host 4-double buffer ``[threshold, score, precision, recall]`` (nullable)
 * \param[out] out_merged_booster Optional host pointer receiving merged Booster handle (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleSelectAndMergeCUDA(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_families,
    int is_binary,
    double sigmoid,
    int method_kind,
    const double* alphas,
    int num_alphas,
    int top_k,
    int caruana_steps,
    int fit_intercept,
    int threshold_metric,
    double threshold_beta,
    const BoosterHandle* member_handles,
    const int* member_family_ids,
    const int* member_num_iterations,
    int num_members,
    int soft_labels,
    int regression_guard,
    int allow_non_finite,
    int device_id,
    double* out_weights,
    double* out_intercept,
    double* out_best_alpha,
    double* out_oof_loss,
    int* out_pred_space,
    double* out_threshold_stats,
    BoosterHandle* out_merged_booster);

/*!
 * \brief Regression ensemble weights chosen by the weighted Pearson correlation over all rows pooled.
 *
 * Unlike the squared-error selectors of ``FLC_EnsembleSelectAndMerge``, this does not depend on the units of the
 * candidates: they are compared and averaged as standardized columns. The result is flattened to one weight per raw
 * column and an intercept. A least-squares fit puts it on the label's scale, which leaves the correlation unchanged, so
 * ``oof * weights + intercept`` predicts the label and can be returned as one merged Booster. All weights are
 * nonnegative.
 *
 * Two passes over the rows build the covariance matrix of the candidates and the label in every fold; selection and
 * cross-validation work on those matrices. With ``fold_ids``, the whole procedure (choice of candidates, scaling,
 * weights, calibration) is also repeated on the training side of each fold, and the correlation of the pooled held-out
 * predictions is reported and picks the shrinkage.
 *
 * Rows with weight zero are ignored, but must be finite. A constant candidate gets weight zero. The call fails if the
 * label is constant, every candidate is constant, or all weights are zero. If no candidate correlates positively with
 * the label, the blend is the best single candidate, and a warning is logged.
 *
 * \param oof             Row-major ``(n_rows, n_models)`` matrix of finite out-of-fold predictions. For a random forest
 *                        that is to be merged, the average over its trees and not the raw sum
 * \param y               Label ``[n_rows]``
 * \param sample_weight   Finite nonnegative row weights ``[n_rows]``, or NULL for 1
 * \param fold_ids        Fold of each row ``[n_rows]``, or NULL
 * \param n_rows          Number of rows
 * \param n_models        Number of candidates
 * \param method_kind     0 = best single candidate, 1 = equal weights (as standardized columns) for the ``top_k`` best,
 *                        2 = nonnegative blend with the highest correlation
 * \param top_k           Number of candidates for ``method_kind == 1``
 * \param shrinkages      For ``method_kind == 2``: values in [0, 1] that move the standardized weights from the best
 *                        blend (0) towards equal weights (1). Several values need ``fold_ids``. NULL for 0
 * \param num_shrinkages  Length of ``shrinkages``; must be 0 for the other methods
 * \param fit_intercept   Zero to leave the intercept at 0
 * \param member_handles        Optional Boosters to merge, for example one per candidate and fold ``[num_members]``.
 *                              If a candidate's objective has a link function (or ``reg_sqrt``), its column of ``oof``
 *                              holds raw scores and is converted first; its weight applies to the converted scores
 * \param member_family_ids     Candidate each member belongs to ``[num_members]``; its weight is split evenly
 * \param member_num_iterations Optional iterations to use per member (<= 0 for all) ``[num_members]``
 * \param num_members           Number of members, 0 for no merge
 * \param num_threads     CPU threads (<= 0 for the default). The result does not depend on it
 * \param[out] out_weights             Weight of each raw column ``[n_models]``
 * \param[out] out_intercept           Optional intercept
 * \param[out] out_shrinkage           Optional shrinkage used
 * \param[out] out_correlation         Optional correlation of the combination on the rows it was fitted on
 * \param[out] out_heldout_correlation Optional held-out correlation; NaN with fewer than two folds
 * \param[out] out_model_correlations  Optional correlation of each candidate ``[n_models]``; NaN if constant
 * \param[out] out_merged_booster      Optional merged Booster. NULL if there are no members, or if a selected candidate
 *                                    has a link function, because one Booster cannot represent that combination
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleSelectPearson(const double* oof,
                                               const double* y,
                                               const double* sample_weight,
                                               const uint8_t* fold_ids,
                                               int64_t n_rows,
                                               int n_models,
                                               int method_kind,
                                               int top_k,
                                               const double* shrinkages,
                                               int num_shrinkages,
                                               int fit_intercept,
                                               const BoosterHandle* member_handles,
                                               const int* member_family_ids,
                                               const int* member_num_iterations,
                                               int num_members,
                                               int num_threads,
                                               double* out_weights,
                                               double* out_intercept,
                                               double* out_shrinkage,
                                               double* out_correlation,
                                               double* out_heldout_correlation,
                                               double* out_model_correlations,
                                               BoosterHandle* out_merged_booster);

/*!
 * \brief CUDA-accelerated Pearson-correlation regression ensemble selector over host or device OOF matrices.
 *
 * CUDA counterpart to ``FLC_EnsembleSelectPearson``. Accepts ``oof``, ``y``, ``sample_weight``, and ``fold_ids``
 * as either CUDA device/managed pointers (zero row-sized host copies) or host pointers. Computes per-column
 * ranges, per-fold shifted/scaled means, and per-fold centered covariance matrices on GPU, transferring only the
 * compact ``F x (M+1)^2`` fold moments to host for exact selection, CV shrinkage, and calibration.
 *
 * \param oof Row-major ``(n_rows, n_models)`` finite OOF prediction matrix (CUDA device or host pointer)
 * \param y Length-``n_rows`` label vector (CUDA device or host pointer)
 * \param sample_weight Optional length-``n_rows`` non-negative row weights (CUDA device or host pointer, nullable)
 * \param fold_ids Optional length-``n_rows`` uint8 fold IDs (CUDA device or host pointer, nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_models Number of candidates (> 0)
 * \param method_kind 0 = best, 1 = top_k, 2 = nonnegative Pearson blend
 * \param top_k Number of candidates for ``method_kind == 1``
 * \param shrinkages Optional host array of shrinkage values in [0, 1] for ``method_kind == 2`` (nullable)
 * \param num_shrinkages Length of ``shrinkages`` (0 for other methods)
 * \param fit_intercept Zero to leave intercept at 0
 * \param member_handles Optional host length-``num_members`` Boosters to merge (nullable)
 * \param member_family_ids Optional host length-``num_members`` candidate IDs per member (nullable)
 * \param member_num_iterations Optional host length-``num_members`` iteration caps per member (nullable)
 * \param num_members Number of members (0 for no merge)
 * \param device_id CUDA device ordinal (< 0 infers from device pointers or uses current device)
 * \param[out] out_weights Pre-allocated host length-``n_models`` weights
 * \param[out] out_intercept Optional host intercept (nullable)
 * \param[out] out_shrinkage Optional host shrinkage selected (nullable)
 * \param[out] out_correlation Optional host full-data correlation (nullable)
 * \param[out] out_heldout_correlation Optional host held-out correlation (nullable)
 * \param[out] out_model_correlations Optional host length-``n_models`` individual candidate correlations (nullable)
 * \param[out] out_merged_booster Optional host merged Booster handle (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleSelectPearsonCUDA(const double* oof,
                                                   const double* y,
                                                   const double* sample_weight,
                                                   const uint8_t* fold_ids,
                                                   int64_t n_rows,
                                                   int n_models,
                                                   int method_kind,
                                                   int top_k,
                                                   const double* shrinkages,
                                                   int num_shrinkages,
                                                   int fit_intercept,
                                                   const BoosterHandle* member_handles,
                                                   const int* member_family_ids,
                                                   const int* member_num_iterations,
                                                   int num_members,
                                                   int device_id,
                                                   double* out_weights,
                                                   double* out_intercept,
                                                   double* out_shrinkage,
                                                   double* out_correlation,
                                                   double* out_heldout_correlation,
                                                   double* out_model_correlations,
                                                   BoosterHandle* out_merged_booster);

/*!
 * \brief Refit the tree model using the new data (online learning).
 * \param handle Handle of booster
 * \param leaf_preds Pointer to predicted leaf indices
 * \param nrow Number of rows of ``leaf_preds``
 * \param ncol Number of columns of ``leaf_preds``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterRefit(BoosterHandle handle,
                                        const int32_t* leaf_preds,
                                        int32_t nrow,
                                        int32_t ncol);

/*!
 * \brief Refit a model to several targets that share the rows and features, reusing one set of leaf predictions.
 *
 * Every target gives the model that ``FLC_BoosterCreateContinued`` (on ``train_data`` with that label) and
 * ``FLC_BoosterRefit`` give, starting from ``handle`` each time. ``handle`` is not changed.
 * \param handle Handle of the booster to refit
 * \param leaf_preds Row-major leaf indices of the rows (``C_API_PREDICT_LEAF_INDEX``), one column per tree
 * \param nrow Number of rows of ``leaf_preds``, equal to the number of rows of ``train_data``
 * \param ncol Number of columns of ``leaf_preds``, equal to the number of trees of the model
 * \param train_data The rows to refit on, with their weights, init scores and groups. Its label is replaced during
 *                   the call and restored at the end, so no other thread may use the Dataset meanwhile
 * \param parameters Parameters of the refit boosters, among them ``refit_decay_rate``
 * \param targets ``num_targets`` labels of ``nrow`` values each, one target after the other
 * \param num_targets Number of targets
 * \param[out] out_handles Array of ``num_targets`` handles, one refit booster per target; free each with
 *                         ``FLC_BoosterFree``. They hold no training data: to train one further, merge it into a new
 *                         booster. On failure nothing is written
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterRefitMany(BoosterHandle handle,
                                          const int32_t* leaf_preds,
                                          int32_t nrow,
                                          int32_t ncol,
                                          DatasetHandle train_data,
                                          const char* parameters,
                                          const float* targets,
                                          int32_t num_targets,
                                          BoosterHandle* out_handles);

/*!
 * \brief ``FLC_BoosterRefitMany`` for a dense matrix: predicts the leaf indices of the rows itself, once.
 * \note With ``device_type=cuda`` in ``parameters`` the trees are traversed on the GPU.
 * \param handle Handle of the booster to refit
 * \param data Pointer to the raw feature values of the rows of ``train_data``
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param is_row_major 1 for row-major, 0 for column-major
 * \param predict_parameters Parameters of the leaf prediction, may be empty
 * \param train_data See ``FLC_BoosterRefitMany``
 * \param parameters See ``FLC_BoosterRefitMany``
 * \param targets See ``FLC_BoosterRefitMany``
 * \param num_targets See ``FLC_BoosterRefitMany``
 * \param[out] out_handles See ``FLC_BoosterRefitMany``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterRefitManyForMat(BoosterHandle handle,
                                                const void* data,
                                                int data_type,
                                                int32_t nrow,
                                                int32_t ncol,
                                                int is_row_major,
                                                const char* predict_parameters,
                                                DatasetHandle train_data,
                                                const char* parameters,
                                                const float* targets,
                                                int32_t num_targets,
                                                BoosterHandle* out_handles);

/*!
 * \brief Update the model by specifying gradient and Hessian directly
 *        (this can be used to support customized loss functions).
 * \note
 * The length of the arrays referenced by ``grad`` and ``hess`` must be equal to
 * ``num_class * num_train_data``, this is not verified by the library, the caller must ensure this.
 * \param handle Handle of booster
 * \param grad The first order derivative (gradient) statistics
 * \param hess The second order derivative (Hessian) statistics
 * \param[out] produced_empty_tree 1 means the tree(s) produced by this iteration did not have any splits.
 *                         This usually means that training is "finished" (calling this function again will not change the model's predictions).
 *                         However, that is not always the case.
 *                         For example, if you have added any randomness (like column sampling by setting ``feature_fraction_bynode < 1.0``),
 *                         it is possible that another call to this function would produce a non-empty tree.
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterUpdateOneIterCustom(BoosterHandle handle,
                                                      const float* grad,
                                                      const float* hess,
                                                      int* produced_empty_tree);

/*!
 * \brief Rollback one iteration.
 * \param handle Handle of booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterRollbackOneIter(BoosterHandle handle);

/*!
 * \brief Rollback a booster to a specific total iteration count in one step, restoring exact
 *        historical tree scales (``model_shrink_rate``, ``nesterov``) and rebuilding cached
 *        training and validation scores once.
 * \param handle Handle of booster
 * \param target_iteration Total iteration count to keep (must be >= 0 and >= ``num_init_iteration``;
 *                         values >= current iteration are a no-op)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterRollbackToIteration(BoosterHandle handle,
                                                    int target_iteration);

/*!
 * \brief Query whether keeping iterations past ``target_iteration`` would alter predictions or
 *        stateful objective history at ``target_iteration`` (for example under ``model_shrink_rate``,
 *        ``nesterov``, ``dart`` tree normalization, or stateful objectives such as ``fairgbm`` and
 *        ``negbin``). Returns 0 in ``out_needed`` for targets that are negative, before
 *        ``num_init_iteration``, or at/above the current iteration.
 * \param handle Handle of booster
 * \param target_iteration Target total iteration count
 * \param[out] out_needed Non-zero if ``FLC_BoosterRollbackToIteration`` is required to reproduce
 *                        the exact checkpoint at ``target_iteration``, 0 otherwise
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterNeedsPrefixRollback(BoosterHandle handle,
                                                    int target_iteration,
                                                    int* out_needed);

/*!
 * \brief Get index of the current boosting iteration.
 * \param handle Handle of booster
 * \param[out] out_iteration Index of the current boosting iteration
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetCurrentIteration(BoosterHandle handle,
                                                      int* out_iteration);

/*!
 * \brief Get when ``oob_early_stopping_window`` stopped each output (target) of the model.
 * \note Not part of saved model files. A copy of a Booster made with ``FLC_BoosterClone`` keeps it.
 * \param handle Handle of booster
 * \param capacity Number of elements ``out_iterations`` can hold
 * \param[out] out_len Number of outputs, or 0 when the window is off (at most ``capacity`` elements are written)
 * \param[out] out_iterations Per output, the number of iterations of the model when it stopped, or 0 if it has not
 * stopped; may be NULL when ``capacity`` is 0
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetOOBStopIterations(BoosterHandle handle,
                                                     int capacity,
                                                     int* out_len,
                                                     int* out_iterations);

/*!
 * \brief Get number of trees per iteration.
 * \param handle Handle of booster
 * \param[out] out_tree_per_iteration Number of trees per iteration
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterNumModelPerIteration(BoosterHandle handle,
                                                       int* out_tree_per_iteration);

/*!
 * \brief Get number of weak sub-models.
 * \param handle Handle of booster
 * \param[out] out_models Number of weak sub-models
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterNumberOfTotalModel(BoosterHandle handle,
                                                     int* out_models);

/*!
 * \brief Get number of evaluation metrics.
 * \param handle Handle of booster
 * \param[out] out_len Total number of evaluation metrics
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetEvalCounts(BoosterHandle handle,
                                                int* out_len);

/*!
 * \brief Get names of evaluation metrics.
 * \param handle Handle of booster
 * \param len Number of ``char*`` pointers stored at ``out_strs``.
 *            If smaller than the max size, only this many strings are copied
 * \param[out] out_len Total number of evaluation metrics
 * \param buffer_len Size of pre-allocated strings.
 *                   Content is copied up to ``buffer_len - 1`` and null-terminated
 * \param[out] out_buffer_len String sizes required to do the full string copies
 * \param[out] out_strs Names of evaluation metrics, should pre-allocate memory
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetEvalNames(BoosterHandle handle,
                                               const int len,
                                               int* out_len,
                                               const size_t buffer_len,
                                               size_t* out_buffer_len,
                                               char** out_strs);

/*!
 * \brief Get names of features.
 * \param handle Handle of booster
 * \param len Number of ``char*`` pointers stored at ``out_strs``.
 *            If smaller than the max size, only this many strings are copied
 * \param[out] out_len Total number of features
 * \param buffer_len Size of pre-allocated strings.
 *                   Content is copied up to ``buffer_len - 1`` and null-terminated
 * \param[out] out_buffer_len String sizes required to do the full string copies
 * \param[out] out_strs Names of features, should pre-allocate memory
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetFeatureNames(BoosterHandle handle,
                                                  const int len,
                                                  int* out_len,
                                                  const size_t buffer_len,
                                                  size_t* out_buffer_len,
                                                  char** out_strs);

/*!
 * \brief Check that the feature names of the data match the ones used to train the booster.
 * \param handle Handle of booster
 * \param data_names Array with the feature names in the data
 * \param data_num_features Number of features in the data
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterValidateFeatureNames(BoosterHandle handle,
                                                       const char** data_names,
                                                       int data_num_features);

/*!
 * \brief Get number of features.
 * \param handle Handle of booster
 * \param[out] out_len Total number of features
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetNumFeature(BoosterHandle handle,
                                                int* out_len);

/*!
 * \brief Get evaluation for training data and validation data.
 * \note
 *   1. You should call ``FLC_BoosterGetEvalNames`` first to get the names of evaluation metrics.
 *   2. You should pre-allocate memory for ``out_results``, you can get its length by ``FLC_BoosterGetEvalCounts``.
 * \param handle Handle of booster
 * \param data_idx Index of data, 0: training data, 1: 1st validation data, 2: 2nd validation data and so on
 * \param[out] out_len Length of output result
 * \param[out] out_results Array with evaluation results
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetEval(BoosterHandle handle,
                                          int data_idx,
                                          int* out_len,
                                          double* out_results);

/*!
 * \brief Get number of predictions for training data and validation data
 *        (this can be used to support customized evaluation functions).
 * \param handle Handle of booster
 * \param data_idx Index of data, 0: training data, 1: 1st validation data, 2: 2nd validation data and so on
 * \param[out] out_len Number of predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetNumPredict(BoosterHandle handle,
                                                int data_idx,
                                                int64_t* out_len);

/*!
 * \brief Get prediction for training data and validation data.
 * \note
 * You should pre-allocate memory for ``out_result``, its length is equal to ``num_class * num_data``.
 * \param handle Handle of booster
 * \param data_idx Index of data, 0: training data, 1: 1st validation data, 2: 2nd validation data and so on
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetPredict(BoosterHandle handle,
                                             int data_idx,
                                             int64_t* out_len,
                                             double* out_result);

/*!
 * \brief Make prediction for file.
 * \param handle Handle of booster
 * \param data_filename Filename of file with data
 * \param data_has_header Whether file has header or not
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param result_filename Filename of result file in which predictions will be written
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForFile(BoosterHandle handle,
                                                 const char* data_filename,
                                                 int data_has_header,
                                                 int predict_type,
                                                 int start_iteration,
                                                 int num_iteration,
                                                 const char* parameter,
                                                 const char* result_filename);

/*!
 * \brief Make prediction for file, returning the predictions in memory instead of writing a result file.
 * \note
 * The result array is allocated by Falcata; release it with ``FLC_BoosterFreePredictForFileResult``.
 * The values are those ``FLC_BoosterPredictForFile`` writes (in the same row order), at full double precision.
 * \param handle Handle of booster
 * \param data_filename Filename of file with data
 * \param data_has_header Whether file has header or not
 * \param predict_type What should be predicted, as for ``FLC_BoosterPredictForFile``
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_num_row Number of rows predicted
 * \param[out] out_len Length of the result array (``out_num_row`` times the number of values per row)
 * \param[out] out_result Row-major predictions; nullptr when there are none
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForFileToArray(BoosterHandle handle,
                                                        const char* data_filename,
                                                        int data_has_header,
                                                        int predict_type,
                                                        int start_iteration,
                                                        int num_iteration,
                                                        const char* parameter,
                                                        int64_t* out_num_row,
                                                        int64_t* out_len,
                                                        double** out_result);

/*!
 * \brief Release the result of ``FLC_BoosterPredictForFileToArray``.
 * \param result The ``out_result`` it returned (nullptr is allowed)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterFreePredictForFileResult(double* result);

/*!
 * \brief Get number of predictions.
 * \param handle Handle of booster
 * \param num_row Number of rows
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param[out] out_len Length of prediction
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCalcNumPredict(BoosterHandle handle,
                                                 int num_row,
                                                 int predict_type,
                                                 int start_iteration,
                                                 int num_iteration,
                                                 int64_t* out_len);

/*!
 * \brief Release FastConfig object.
 *
 * \param fastConfig Handle to the FastConfig object acquired with a ``*FastInit()`` method.
 * \return 0 when it succeeds, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FastConfigFree(FastConfigHandle fastConfig);

/*!
 * \brief Make prediction for a new dataset in CSR format.
 * \note
 * You should pre-allocate memory for ``out_result``:
 *   - for normal and raw score, its length is equal to ``num_class * num_data``;
 *   - for leaf index, its length is equal to ``num_class * num_data * num_iteration``;
 *   - for feature contributions, its length is equal to ``num_class * num_data * (num_feature + 1)``.
 * \param handle Handle of booster
 * \param indptr Pointer to row headers
 * \param indptr_type Type of ``indptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nindptr Number of rows in the matrix + 1
 * \param nelem Number of nonzero elements in the matrix
 * \param num_col Number of columns
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForCSR(BoosterHandle handle,
                                                const void* indptr,
                                                int indptr_type,
                                                const int32_t* indices,
                                                const void* data,
                                                int data_type,
                                                int64_t nindptr,
                                                int64_t nelem,
                                                int64_t num_col,
                                                int predict_type,
                                                int start_iteration,
                                                int num_iteration,
                                                const char* parameter,
                                                int64_t* out_len,
                                                double* out_result);

/*!
 * \brief Make sparse prediction for a new dataset in CSR or CSC format. Currently only used for feature contributions.
 * \note
 * The outputs are pre-allocated, as they can vary for each invocation, but the shape should be the same:
 *   - for feature contributions, the shape of sparse matrix will be ``num_class * num_data * (num_feature + 1)``.
 * The output indptr_type for the sparse matrix will be the same as the given input indptr_type.
 * Call ``FLC_BoosterFreePredictSparse`` to deallocate resources.
 * \param handle Handle of booster
 * \param indptr Pointer to row headers for CSR or column headers for CSC
 * \param indptr_type Type of ``indptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices for CSR or row indices for CSC
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nindptr Number of entries in ``indptr``
 * \param nelem Number of nonzero elements in the matrix
 * \param num_col_or_row Number of columns for CSR or number of rows for CSC
 * \param predict_type What should be predicted, only feature contributions supported currently
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param matrix_type Type of matrix input and output, can be ``C_API_MATRIX_TYPE_CSR`` or ``C_API_MATRIX_TYPE_CSC``
 * \param[out] out_len Length of output data and output indptr (pointer to an array with two entries where to write them)
 * \param[out] out_indptr Pointer to output row headers for CSR or column headers for CSC
 * \param[out] out_indices Pointer to sparse column indices for CSR or row indices for CSC
 * \param[out] out_data Pointer to sparse data space
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictSparseOutput(BoosterHandle handle,
                                                      const void* indptr,
                                                      int indptr_type,
                                                      const int32_t* indices,
                                                      const void* data,
                                                      int data_type,
                                                      int64_t nindptr,
                                                      int64_t nelem,
                                                      int64_t num_col_or_row,
                                                      int predict_type,
                                                      int start_iteration,
                                                      int num_iteration,
                                                      const char* parameter,
                                                      int matrix_type,
                                                      int64_t* out_len,
                                                      void** out_indptr,
                                                      int32_t** out_indices,
                                                      void** out_data);

/*!
 * \brief Method corresponding to ``FLC_BoosterPredictSparseOutput`` to free the allocated data.
 * \param indptr Pointer to output row headers or column headers to be deallocated
 * \param indices Pointer to sparse indices to be deallocated
 * \param data Pointer to sparse data space to be deallocated
 * \param indptr_type Type of ``indptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterFreePredictSparse(void* indptr, int32_t* indices, void* data, int indptr_type, int data_type);

/*!
 * \brief Make prediction for a new dataset in CSR format. This method re-uses the internal predictor structure
 *        from previous calls and is optimized for single row invocation.
 * \note
 * You should pre-allocate memory for ``out_result``:
 *   - for normal and raw score, its length is equal to ``num_class * num_data``;
 *   - for leaf index, its length is equal to ``num_class * num_data * num_iteration``;
 *   - for feature contributions, its length is equal to ``num_class * num_data * (num_feature + 1)``.
 * \param handle Handle of booster
 * \param indptr Pointer to row headers
 * \param indptr_type Type of ``indptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nindptr Number of rows in the matrix + 1
 * \param nelem Number of nonzero elements in the matrix
 * \param num_col Number of columns
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForCSRSingleRow(BoosterHandle handle,
                                                         const void* indptr,
                                                         int indptr_type,
                                                         const int32_t* indices,
                                                         const void* data,
                                                         int data_type,
                                                         int64_t nindptr,
                                                         int64_t nelem,
                                                         int64_t num_col,
                                                         int predict_type,
                                                         int start_iteration,
                                                         int num_iteration,
                                                         const char* parameter,
                                                         int64_t* out_len,
                                                         double* out_result);

/*!
 * \brief Initialize and return a ``FastConfigHandle`` for use with ``FLC_BoosterPredictForCSRSingleRowFast``.
 *
 * Release the ``FastConfig`` by passing its handle to ``FLC_FastConfigFree`` when no longer needed.
 *
 * \param handle Booster handle
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param num_col Number of columns
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_fastConfig FastConfig object with which you can call ``FLC_BoosterPredictForCSRSingleRowFast``
 * \return 0 when it succeeds, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForCSRSingleRowFastInit(BoosterHandle handle,
                                                                 const int predict_type,
                                                                 const int start_iteration,
                                                                 const int num_iteration,
                                                                 const int data_type,
                                                                 const int64_t num_col,
                                                                 const char* parameter,
                                                                 FastConfigHandle *out_fastConfig);

/*!
 * \brief Faster variant of ``FLC_BoosterPredictForCSRSingleRow``.
 *
 * Score single rows after setup with ``FLC_BoosterPredictForCSRSingleRowFastInit``.
 *
 * By removing the setup steps from this call extra optimizations can be made like
 * initializing the config only once, instead of once per call.
 *
 * \note
 *   Setting up the number of threads is only done once at ``FLC_BoosterPredictForCSRSingleRowFastInit``
 *   instead of at each prediction.
 *   If you use a different number of threads in other calls, you need to start the setup process over,
 *   or that number of threads will be used for these calls as well.
 *
 * \note
 * You should pre-allocate memory for ``out_result``:
 *   - for normal and raw score, its length is equal to ``num_class * num_data``;
 *   - for leaf index, its length is equal to ``num_class * num_data * num_iteration``;
 *   - for feature contributions, its length is equal to ``num_class * num_data * (num_feature + 1)``.
 *
 * \param fastConfig_handle FastConfig object handle returned by ``FLC_BoosterPredictForCSRSingleRowFastInit``
 * \param indptr Pointer to row headers
 * \param indptr_type Type of ``indptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices
 * \param data Pointer to the data space
 * \param nindptr Number of rows in the matrix + 1
 * \param nelem Number of nonzero elements in the matrix
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForCSRSingleRowFast(FastConfigHandle fastConfig_handle,
                                                             const void* indptr,
                                                             const int indptr_type,
                                                             const int32_t* indices,
                                                             const void* data,
                                                             const int64_t nindptr,
                                                             const int64_t nelem,
                                                             int64_t* out_len,
                                                             double* out_result);

/*!
 * \brief Initialize and return a ``FastConfigHandle`` for use with ``FLC_BoosterPredictForCSRFast``.
 *
 * Pre-parses prediction parameters and pre-initializes the internal predictor so repeated single-row
 * or multi-row CSR sparse matrix predictions avoid per-call config parsing and predictor construction.
 * Release the ``FastConfig`` by passing its handle to ``FLC_FastConfigFree`` when no longer needed.
 *
 * \param handle Booster handle
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param num_col Number of columns
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_num_pred_one_row Optional (may be nullptr) number of predicted values per row
 * \param[out] out_fastConfig FastConfig object with which you can call ``FLC_BoosterPredictForCSRFast``
 * \return 0 when it succeeds, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForCSRFastInit(BoosterHandle handle,
                                                      const int predict_type,
                                                      const int start_iteration,
                                                      const int num_iteration,
                                                      const int data_type,
                                                      const int64_t num_col,
                                                      const char* parameter,
                                                      int64_t* out_num_pred_one_row,
                                                      FastConfigHandle* out_fastConfig);

/*!
 * \brief Faster variant of ``FLC_BoosterPredictForCSR`` supporting any ``nrow >= 0`` (single-row and batch).
 *
 * Reuses the pre-parsed configuration and pre-initialized predictor inside ``fastConfig_handle``
 * created with ``FLC_BoosterPredictForCSRFastInit``. Thread-safe for concurrent predictions on the
 * same ``FastConfigHandle``; automatically refreshes if the booster is mutated, or fails if the
 * per-row output width changed.
 *
 * \param fastConfig_handle FastConfig object handle returned by ``FLC_BoosterPredictForCSRFastInit``
 * \param indptr Pointer to row headers (may be nullptr when ``nindptr == 1``, i.e. 0 rows)
 * \param indptr_type Type of ``indptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices (may be nullptr when ``nelem == 0``)
 * \param data Pointer to the data space (may be nullptr when ``nelem == 0``)
 * \param nindptr Number of rows in the matrix + 1 (>= 1)
 * \param nelem Number of nonzero elements in the matrix (>= 0)
 * \param[out] out_len Optional (may be nullptr) length of output result
 * \param[out] out_result Pointer to pre-allocated array with predictions (may be nullptr when ``nindptr == 1``)
 * \return 0 when it succeeds, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForCSRFast(FastConfigHandle fastConfig_handle,
                                                  const void* indptr,
                                                  const int indptr_type,
                                                  const int32_t* indices,
                                                  const void* data,
                                                  const int64_t nindptr,
                                                  const int64_t nelem,
                                                  int64_t* out_len,
                                                  double* out_result);

/*!
 * \brief Make prediction for a new dataset in CSC format.
 * \note
 * You should pre-allocate memory for ``out_result``:
 *   - for normal and raw score, its length is equal to ``num_class * num_data``;
 *   - for leaf index, its length is equal to ``num_class * num_data * num_iteration``;
 *   - for feature contributions, its length is equal to ``num_class * num_data * (num_feature + 1)``.
 * \param handle Handle of booster
 * \param col_ptr Pointer to column headers
 * \param col_ptr_type Type of ``col_ptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to row indices
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param ncol_ptr Number of columns in the matrix + 1
 * \param nelem Number of nonzero elements in the matrix
 * \param num_row Number of rows
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iteration for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForCSC(BoosterHandle handle,
                                                const void* col_ptr,
                                                int col_ptr_type,
                                                const int32_t* indices,
                                                const void* data,
                                                int data_type,
                                                int64_t ncol_ptr,
                                                int64_t nelem,
                                                int64_t num_row,
                                                int predict_type,
                                                int start_iteration,
                                                int num_iteration,
                                                const char* parameter,
                                                int64_t* out_len,
                                                double* out_result);

/*!
 * \brief Make prediction for a dense matrix with the native CUDA predictor.
 * \note
 * Requires a CUDA build of Falcata. Every row is routed to the same leaves as by ``FLC_BoosterPredictForMat``; leaf
 * indices and feature contributions equal its result bit for bit. Raw scores (and the normal predictions converted from
 * them by the same host code) depend on ``deterministic``:
 *   - 0 (the default mode): each output adds its leaf values in a fixed pairwise order (groups of 8 iterations in tree
 *     order, then a binary tree over the groups), which lets the device spread one row's trees over many threads. The
 *     order depends only on the iteration range, so a row gets the same bits in any batch, call and GPU; it differs
 *     from the CPU predictor's in-order sum by rounding only (see docs/performance.md for measured differences);
 *   - 1: each output adds its leaf values in tree order, bit-identical to ``FLC_BoosterPredictForMat``.
 * Vector-leaf models always add in tree order.
 * Host inputs (``data_on_device`` 0) are copied to the device in row chunks; device inputs are read in place.
 * You should pre-allocate ``out_result``, in the same memory as ``data`` (host or device):
 *   - for normal and raw score, ``num_class * nrow`` doubles, row-major;
 *   - for leaf index, ``num_class * nrow * num_iteration`` ``int32_t`` values, row-major;
 *   - for feature contributions, ``num_class * nrow * (num_feature + 1)`` doubles, row-major.
 * \param handle Handle of booster
 * \param data Pointer to the data, in host or device memory
 * \param data_type Type of ``data`` pointer, ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows (64-bit: no limit beyond device memory per chunk)
 * \param ncol Number of columns
 * \param row_stride Distance in elements between consecutive rows (a host input must be C- or F-contiguous)
 * \param col_stride Distance in elements between consecutive columns
 * \param data_on_device 1 when ``data`` and ``out_result`` are device pointers, 0 for host memory
 * \param stream ``cudaStream_t`` the device input was produced on (the prediction runs on it); nullptr for the
 *        legacy default stream. Ignored for host inputs
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iteration for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction (``predict_disable_shape_check``, ``gpu_device_id``)
 * \param deterministic 1 to add each output's leaf values in tree order (bit-identical to the CPU predictor), 0 for the
 *        default pairwise order (see the note)
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \param[out] out_stats Four values: device bytes of the cached packed model, device bytes of this call's buffers,
 *        number of row chunks, rows per chunk (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMatCUDA(BoosterHandle handle,
                                                    const void* data,
                                                    int data_type,
                                                    int64_t nrow,
                                                    int32_t ncol,
                                                    int64_t row_stride,
                                                    int64_t col_stride,
                                                    int data_on_device,
                                                    void* stream,
                                                    int predict_type,
                                                    int start_iteration,
                                                    int num_iteration,
                                                    const char* parameter,
                                                    int deterministic,
                                                    int64_t* out_len,
                                                    void* out_result,
                                                    int64_t* out_stats);

/*!
 * \brief Predict exact TreeSHAP feature contributions and fold them onto the input columns on the GPU before
 *        copying the result to the host (or writing directly to device memory), matching
 *        ``FLC_BoosterPredictForMatCUDA(..., C_API_PREDICT_CONTRIB)`` followed by ``FLC_BoosterContribToInput``.
 * \note
 * For models with embedded pools (``CatCTRPool``, ``FeaturePool``, ``ObliquePool``) or custom ``column_sources``,
 * folding happens per row chunk on the GPU so only ``nrow * num_outputs * (num_input_cols + 1)`` doubles are
 * transferred to host memory instead of ``nrow * num_outputs * (num_model_features + 1)``. Random-forest averaging
 * and hybrid composite temperature scaling are applied on the GPU identically to ``FLC_BoosterContribToInput``.
 * To query the required output length before allocating ``out_result``, call ``FLC_BoosterContribToInput`` with
 * ``contrib = NULL``, ``contrib_len = 0``, ``out_capacity = 0``, ``out = NULL``, and the same ``nrow``,
 * ``start_iteration``, ``num_iteration``, ``column_sources``, and ``num_source_columns``.
 * \param handle Handle of booster
 * \param data Pointer to dense input matrix (host C/F-contiguous or device pointer when ``data_on_device != 0``)
 * \param data_type Type of ``data``, ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param row_stride Element stride between consecutive rows
 * \param col_stride Element stride between consecutive columns
 * \param data_on_device 1 if ``data`` is a CUDA device/managed pointer, 0 if host memory
 * \param stream CUDA stream pointer (``cudaStream_t``) for device inputs/outputs; NULL for default stream
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, <= 0 means no limit
 * \param parameter Other parameters for prediction (``gpu_device_id``, ``predict_disable_shape_check``, etc.)
 * \param deterministic 1 for deterministic mode, 0 for default
 * \param column_sources Optional (NULL: none) ``2 * expected_input_cols`` array mapping each model input column to
 *        two source columns in ``[0, num_source_columns)``, with the same semantics as ``FLC_BoosterContribToInput``
 * \param num_source_columns Number of columns ``column_sources`` refers to (ignored when ``column_sources == NULL``)
 * \param out_on_device 1 if ``out_result`` is a CUDA device/managed pointer, 0 if host memory
 * \param[out] out_len Number of doubles written: ``nrow * num_outputs * (out_cols + 1)``
 * \param[out] out_result Pre-allocated buffer of ``*out_len`` doubles (host or device per ``out_on_device``)
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictContribToInputForMatCUDA(BoosterHandle handle,
                                                                const void* data,
                                                                int data_type,
                                                                int64_t nrow,
                                                                int32_t ncol,
                                                                int64_t row_stride,
                                                                int64_t col_stride,
                                                                int data_on_device,
                                                                void* stream,
                                                                int start_iteration,
                                                                int num_iteration,
                                                                const char* parameter,
                                                                int deterministic,
                                                                const int32_t* column_sources,
                                                                int32_t num_source_columns,
                                                                int out_on_device,
                                                                int64_t* out_len,
                                                                double* out_result,
                                                                int64_t* out_stats);

/*!
 * \brief Make predictions for a CSR sparse matrix using the native CUDA predictor.
 * \note
 * Transfers only the sparse nonzero slices of each row chunk to the GPU and evaluates on device (using
 * GPU-native sparse-to-dense scatter for standard widths or O(nnz) GPU binary-search evaluation for
 * ultra-wide sparse matrices), avoiding host-side densification.
 * You should pre-allocate ``out_result`` in host memory:
 *   - for normal and raw score, ``num_class * nrow`` doubles, row-major;
 *   - for leaf index, ``num_class * nrow * num_iteration`` ``int32_t`` values, row-major;
 *   - for feature contributions, ``num_class * nrow * (num_feature + 1)`` doubles, row-major;
 *   - for SHAP interactions, ``num_class * nrow * (num_feature + 1) * (num_feature + 1)`` doubles, row-major.
 * \param handle Handle of booster
 * \param indptr Pointer to row headers (length ``nindptr``)
 * \param indptr_type Type of ``indptr``, ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices (length ``nelem``)
 * \param data Pointer to nonzero values (length ``nelem``)
 * \param data_type Type of ``data``, ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nindptr Number of entries in ``indptr`` (``nrow + 1``)
 * \param nelem Number of nonzero elements
 * \param num_col Number of columns in the sparse matrix
 * \param predict_type What should be predicted (``C_API_PREDICT_NORMAL``, ``_RAW_SCORE``, ``_LEAF_INDEX``,
 *        ``_CONTRIB``, or ``_INTERACTIONS``)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, <= 0 means no limit
 * \param parameter Other parameters for prediction (``predict_disable_shape_check``, ``gpu_device_id``,
 *        ``pred_early_stop``, etc.)
 * \param deterministic 1 for in-order tree summation (CPU bit-identity), 0 for default pairwise order
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to pre-allocated host output buffer
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForCSRCUDA(BoosterHandle handle,
                                                    const void* indptr,
                                                    int indptr_type,
                                                    const int32_t* indices,
                                                    const void* data,
                                                    int data_type,
                                                    int64_t nindptr,
                                                    int64_t nelem,
                                                    int64_t num_col,
                                                    int predict_type,
                                                    int start_iteration,
                                                    int num_iteration,
                                                    const char* parameter,
                                                    int deterministic,
                                                    int64_t* out_len,
                                                    void* out_result,
                                                    int64_t* out_stats);

/*!
 * \brief Predict exact TreeSHAP feature contributions for a CSR sparse matrix and fold them onto the input columns
 *        on the GPU before copying the result to host memory, matching ``FLC_BoosterContribToInput``.
 * \note
 * To query the required output length before allocating ``out_result``, call ``FLC_BoosterContribToInput`` with
 * ``contrib = NULL``, ``contrib_len = 0``, ``out_capacity = 0``, ``out = NULL``, and the same ``nrow``,
 * ``start_iteration``, ``num_iteration``, ``column_sources``, and ``num_source_columns``.
 * \param handle Handle of booster
 * \param indptr Pointer to row headers (length ``nindptr``)
 * \param indptr_type Type of ``indptr``, ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices (length ``nelem``)
 * \param data Pointer to nonzero values (length ``nelem``)
 * \param data_type Type of ``data``, ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nindptr Number of entries in ``indptr`` (``nrow + 1``)
 * \param nelem Number of nonzero elements
 * \param num_col Number of columns in the sparse matrix
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, <= 0 means no limit
 * \param parameter Other parameters for prediction
 * \param deterministic 1 for deterministic mode, 0 for default
 * \param column_sources Optional (NULL: none) ``2 * expected_input_cols`` array mapping each model input column to
 *        two source columns in ``[0, num_source_columns)``, as in ``FLC_BoosterContribToInput``
 * \param num_source_columns Number of columns ``column_sources`` refers to (ignored when ``column_sources == NULL``)
 * \param[out] out_len Number of doubles written: ``nrow * num_outputs * (out_cols + 1)``
 * \param[out] out_result Pointer to pre-allocated host buffer of ``*out_len`` doubles
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictContribToInputForCSRCUDA(BoosterHandle handle,
                                                                const void* indptr,
                                                                int indptr_type,
                                                                const int32_t* indices,
                                                                const void* data,
                                                                int data_type,
                                                                int64_t nindptr,
                                                                int64_t nelem,
                                                                int64_t num_col,
                                                                int start_iteration,
                                                                int num_iteration,
                                                                const char* parameter,
                                                                int deterministic,
                                                                const int32_t* column_sources,
                                                                int32_t num_source_columns,
                                                                int64_t* out_len,
                                                                double* out_result,
                                                                int64_t* out_stats);

/*!
 * \brief Make predictions for a CSC sparse matrix using the native CUDA predictor.
 * \note
 * Converts the CSC columns to sparse CSR in O(nnz) host memory without densification and evaluates on the GPU.
 * Pre-allocate ``out_result`` in host memory with the same element types and sizes as ``FLC_BoosterPredictForCSRCUDA``.
 * \param handle Handle of booster
 * \param col_ptr Pointer to column headers (length ``ncol_ptr``)
 * \param col_ptr_type Type of ``col_ptr``, ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to sorted row indices within each column (length ``nelem``)
 * \param data Pointer to nonzero values (length ``nelem``)
 * \param data_type Type of ``data``, ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param ncol_ptr Number of entries in ``col_ptr`` (``ncol + 1``)
 * \param nelem Number of nonzero elements
 * \param num_row Number of rows in the sparse matrix
 * \param predict_type What should be predicted (``C_API_PREDICT_NORMAL``, ``_RAW_SCORE``, ``_LEAF_INDEX``,
 *        ``_CONTRIB``, or ``_INTERACTIONS``)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, <= 0 means no limit
 * \param parameter Other parameters for prediction
 * \param deterministic 1 for in-order tree summation (CPU bit-identity), 0 for default pairwise order
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to pre-allocated host output buffer
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForCSCCUDA(BoosterHandle handle,
                                                    const void* col_ptr,
                                                    int col_ptr_type,
                                                    const int32_t* indices,
                                                    const void* data,
                                                    int data_type,
                                                    int64_t ncol_ptr,
                                                    int64_t nelem,
                                                    int64_t num_row,
                                                    int predict_type,
                                                    int start_iteration,
                                                    int num_iteration,
                                                    const char* parameter,
                                                    int deterministic,
                                                    int64_t* out_len,
                                                    void* out_result,
                                                    int64_t* out_stats);

/*!
 * \brief Predict exact TreeSHAP feature contributions for a CSC sparse matrix and fold them onto the input columns
 *        on the GPU before copying the result to host memory, matching ``FLC_BoosterContribToInput``.
 * \note
 * To query the required output length before allocating ``out_result``, call ``FLC_BoosterContribToInput`` with
 * ``contrib = NULL``, ``contrib_len = 0``, ``out_capacity = 0``, ``out = NULL``, and the same ``num_row``,
 * ``start_iteration``, ``num_iteration``, ``column_sources``, and ``num_source_columns``.
 * \param handle Handle of booster
 * \param col_ptr Pointer to column headers (length ``ncol_ptr``)
 * \param col_ptr_type Type of ``col_ptr``, ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to sorted row indices within each column (length ``nelem``)
 * \param data Pointer to nonzero values (length ``nelem``)
 * \param data_type Type of ``data``, ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param ncol_ptr Number of entries in ``col_ptr`` (``ncol + 1``)
 * \param nelem Number of nonzero elements
 * \param num_row Number of rows in the sparse matrix
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, <= 0 means no limit
 * \param parameter Other parameters for prediction
 * \param deterministic 1 for deterministic mode, 0 for default
 * \param column_sources Optional (NULL: none) ``2 * expected_input_cols`` array mapping each model input column to
 *        two source columns in ``[0, num_source_columns)``, as in ``FLC_BoosterContribToInput``
 * \param num_source_columns Number of columns ``column_sources`` refers to (ignored when ``column_sources == NULL``)
 * \param[out] out_len Number of doubles written: ``num_row * num_outputs * (out_cols + 1)``
 * \param[out] out_result Pointer to pre-allocated host buffer of ``*out_len`` doubles
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictContribToInputForCSCCUDA(BoosterHandle handle,
                                                                const void* col_ptr,
                                                                int col_ptr_type,
                                                                const int32_t* indices,
                                                                const void* data,
                                                                int data_type,
                                                                int64_t ncol_ptr,
                                                                int64_t nelem,
                                                                int64_t num_row,
                                                                int start_iteration,
                                                                int num_iteration,
                                                                const char* parameter,
                                                                int deterministic,
                                                                const int32_t* column_sources,
                                                                int32_t num_source_columns,
                                                                int64_t* out_len,
                                                                double* out_result,
                                                                int64_t* out_stats);

/*!
 * \brief Make sparse feature-contribution (TreeSHAP) predictions for a CSR or CSC sparse matrix using the
 *        native CUDA predictor, returning compressed sparse output arrays matching ``FLC_BoosterPredictSparseOutput``.
 * \note
 * Evaluates TreeSHAP in bounded device chunks and compacts only nonzero contributions into per-class CSR or CSC
 * arrays so wide sparse inputs never allocate a full dense ``nrow * (num_feature + 1)`` host matrix.
 * Free ``*out_indptr``, ``*out_indices``, and ``*out_data`` with ``FLC_BoosterFreePredictSparse``.
 * \param handle Handle of booster
 * \param indptr Pointer to row headers (CSR) or column headers (CSC)
 * \param indptr_type Type of ``indptr``, ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices (CSR) or sorted row indices (CSC)
 * \param data Pointer to nonzero values
 * \param data_type Type of ``data``, ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nindptr Number of entries in ``indptr``
 * \param nelem Number of nonzero elements
 * \param num_col_or_row Number of columns (CSR) or rows (CSC)
 * \param predict_type Must be ``C_API_PREDICT_CONTRIB``
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, <= 0 means no limit
 * \param parameter Other parameters for prediction
 * \param matrix_type ``C_API_MATRIX_TYPE_CSR`` or ``C_API_MATRIX_TYPE_CSC``
 * \param deterministic 1 for deterministic mode, 0 for default
 * \param[out] out_len 2-element array: ``[total_nnz, total_indptr_len]``
 * \param[out] out_indptr Newly allocated output indptr/colptr array (same dtype as ``indptr_type``)
 * \param[out] out_indices Newly allocated output int32 indices array
 * \param[out] out_data Newly allocated output data array (same dtype as ``data_type``)
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictSparseOutputCUDA(BoosterHandle handle,
                                                        const void* indptr,
                                                        int indptr_type,
                                                        const int32_t* indices,
                                                        const void* data,
                                                        int data_type,
                                                        int64_t nindptr,
                                                        int64_t nelem,
                                                        int64_t num_col_or_row,
                                                        int predict_type,
                                                        int start_iteration,
                                                        int num_iteration,
                                                        const char* parameter,
                                                        int matrix_type,
                                                        int deterministic,
                                                        int64_t* out_len,
                                                        void** out_indptr,
                                                        int32_t** out_indices,
                                                        void** out_data,
                                                        int64_t* out_stats);

/*!
 * \brief Make predictions of several boosters, each on its own dense matrix, with the native CUDA predictor, in as
 *        few launches as the jobs allow.
 * \note
 * Job ``i`` predicts ``data[i]`` (``nrow[i]`` rows, ``ncol[i]`` columns, strides in elements) with ``handles[i]`` over
 * ``num_iteration[i]`` iterations from ``start_iteration[i]``, into ``out_result[i]`` (``num_class * nrow[i]`` doubles,
 * row-major, pre-allocated in the same memory as the data). The same booster, or the same data, may appear in several
 * jobs (e.g. one model at several iteration counts); host data shared by jobs is copied to the device once. Every job
 * gets exactly the result ``FLC_BoosterPredictForMatCUDA`` gives it alone; in the default mode jobs whose models have
 * scalar, non-linear leaves share launches, other jobs (and every job with ``deterministic`` 1) run one after the
 * other. The call returns when every result is written.
 * \param num_jobs Number of jobs
 * \param handles Booster of each job
 * \param data Data pointer of each job: all in host memory, or all in the memory of one device
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``, for every job
 * \param nrow Rows of each job (32-bit, as ``FLC_DatasetCreateFromMats``; one larger matrix goes through
 *        ``FLC_BoosterPredictForMatCUDA``)
 * \param ncol Columns of each job
 * \param row_stride Distance in elements between consecutive rows, per job (host data must be C- or F-contiguous)
 * \param col_stride Distance in elements between consecutive columns, per job
 * \param data_on_device 1 when every ``data`` and ``out_result`` is a device pointer, 0 for host memory
 * \param stream ``cudaStream_t`` the device inputs were produced on (the prediction runs on it); ignored for host data
 * \param predict_type ``C_API_PREDICT_NORMAL`` or ``C_API_PREDICT_RAW_SCORE``
 * \param start_iteration Start iteration of each job
 * \param num_iteration Number of iterations of each job, <= 0 means no limit
 * \param parameter Other parameters for prediction, shared by the jobs (``predict_disable_shape_check``,
 *        ``gpu_device_id``)
 * \param deterministic 1 to add each output's leaf values in tree order (see ``FLC_BoosterPredictForMatCUDA``)
 * \param out_result Output pointer of each job
 * \param[out] out_len Length of each job's result
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoostersPredictForMatCUDA(int num_jobs,
                                                     const BoosterHandle* handles,
                                                     const void* const* data,
                                                     int data_type,
                                                     const int32_t* nrow,
                                                     const int32_t* ncol,
                                                     const int32_t* row_stride,
                                                     const int32_t* col_stride,
                                                     int data_on_device,
                                                     void* stream,
                                                     int predict_type,
                                                     const int* start_iteration,
                                                     const int* num_iteration,
                                                     const char* parameter,
                                                     int deterministic,
                                                     void* const* out_result,
                                                     int64_t* out_len);

/*!
 * \brief Predict dense host matrices for multiple boosters on the CPU in a single call.
 *
 * Job ``i`` writes exactly what ``FLC_BoosterPredictForMat`` writes for ``handles[i]`` on ``data[i]`` with
 * ``start_iteration[i]`` and ``num_iteration[i]``. The jobs share the threads (``num_threads``): a job larger than
 * one thread's share of the call runs on every thread, the others run side by side, one per thread. All distinct
 * booster handles are shared-locked once in pointer order before execution. Available in every build.
 *
 * \param num_jobs Number of prediction jobs (>= 0)
 * \param handles Array of ``num_jobs`` Booster handles (one Booster may appear in several jobs)
 * \param data Array of ``num_jobs`` dense host matrix pointers
 * \param data_type Shared element type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Array of ``num_jobs`` row counts (>= 0)
 * \param ncol Array of ``num_jobs`` column counts (>= 0)
 * \param is_row_major Array of ``num_jobs`` layout flags (1 = C-contiguous row-major, 0 = col-major)
 * \param predict_type ``C_API_PREDICT_NORMAL`` or ``C_API_PREDICT_RAW_SCORE``
 * \param start_iteration Array of ``num_jobs`` start iterations
 * \param num_iteration Array of ``num_jobs`` iteration counts (<= 0 means all)
 * \param parameter Other parameters for prediction, shared by the jobs (nullable)
 * \param[out] out_result Array of ``num_jobs`` pre-allocated ``double`` output buffers, which must not overlap
 * \param[out] out_len Array of ``num_jobs`` output element counts written
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoostersPredictForMat(int num_jobs,
                                               const BoosterHandle* handles,
                                               const void* const* data,
                                               int data_type,
                                               const int32_t* nrow,
                                               const int32_t* ncol,
                                               const int* is_row_major,
                                               int predict_type,
                                               const int* start_iteration,
                                               const int* num_iteration,
                                               const char* parameter,
                                               double* const* out_result,
                                               int64_t* out_len);

/*!
 * \brief Predict dense host matrices for multiple boosters on Apple Silicon Metal in a single call.
 *
 * Each job ``i`` in ``[0, num_jobs)`` predicts ``data[i]`` with ``handles[i]`` using
 * ``start_iteration[i]`` and ``num_iteration[i]``, writing ``double`` scores into ``out_result[i]``
 * and element count into ``out_len[i]``. All distinct booster handles are shared-locked once in
 * deterministic pointer order before execution. Requires a Metal build (``-DUSE_METAL=ON``).
 *
 * \param num_jobs Number of prediction jobs (>= 0)
 * \param handles Array of ``num_jobs`` Booster handles
 * \param data Array of ``num_jobs`` dense host matrix pointers
 * \param data_type Shared element type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Array of ``num_jobs`` row counts (>= 0)
 * \param ncol Array of ``num_jobs`` column counts (>= 0)
 * \param is_row_major Array of ``num_jobs`` layout flags (1 = C-contiguous row-major, 0 = col-major)
 * \param predict_type ``C_API_PREDICT_NORMAL`` or ``C_API_PREDICT_RAW_SCORE``
 * \param start_iteration Array of ``num_jobs`` start iterations
 * \param num_iteration Array of ``num_jobs`` iteration counts (<= 0 means all)
 * \param parameter Shared optional prediction parameter string (nullable)
 * \param deterministic Non-zero for bit-exact CPU parity in tree order
 * \param[out] out_result Array of ``num_jobs`` pre-allocated ``double`` output buffers
 * \param[out] out_len Array of ``num_jobs`` output element counts written
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoostersPredictForMatMetal(int num_jobs,
                                                    const BoosterHandle* handles,
                                                    const void* const* data,
                                                    int data_type,
                                                    const int32_t* nrow,
                                                    const int32_t* ncol,
                                                    const int* is_row_major,
                                                    int predict_type,
                                                    const int* start_iteration,
                                                    const int* num_iteration,
                                                    const char* parameter,
                                                    int deterministic,
                                                    double* const* out_result,
                                                    int64_t* out_len);

/*!
 * \brief Aggregate a ``(nrow, num_members)`` float64 raw-margin matrix natively on CPU or CUDA.
 *
 * Supports ``agg_mode``:
 * - ``0`` (``margin_mean``): weighted sum of shifted margins, then optional binary sigmoid (``sigmoids[0]``).
 * - ``1`` (``prob_mean``): weighted sum of per-member probabilities (or shifted margins when ``is_binary == 0``).
 * - ``2`` (``rank_mean``): weighted sum of per-member tie-averaged normalized ranks in ``[0, 1]``.
 * - ``3`` (``members``): per-member shifted margins or probabilities, output shape ``(nrow, num_members)``.
 *
 * ``raw_margins`` and ``out`` must be non-overlapping; both reside on host when ``is_device == 0``
 * or on CUDA device when ``is_device == 1``. Metadata arrays (``weights``, ``prior_deltas``,
 * ``sigmoids``) are always host pointers (NULL uses uniform ``1/K``, ``0.0``, ``1.0`` respectively).
 *
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleAggregatePredictions(const double* raw_margins,
                                                      int64_t nrow,
                                                      int32_t num_members,
                                                      int agg_mode,
                                                      int is_binary,
                                                      int raw_score,
                                                      const double* weights,
                                                      const double* prior_deltas,
                                                      const double* sigmoids,
                                                      int is_device,
                                                      int device_id,
                                                      void* cuda_stream,
                                                      int num_threads,
                                                      double* out);

/*!
 * \brief Extended ``FLC_EnsembleAggregatePredictions`` adding optional per-member margin scaling.
 *
 * When ``member_scales`` is non-NULL (length ``num_members`` host array of finite doubles),
 * each member's raw margin is scaled before shifting: ``row[k] * member_scales[k] + prior_deltas[k]``.
 * NULL uses ``1.0`` for every member (identical to ``FLC_EnsembleAggregatePredictions``).
 *
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleAggregatePredictionsEx(const double* raw_margins,
                                                        int64_t nrow,
                                                        int32_t num_members,
                                                        int agg_mode,
                                                        int is_binary,
                                                        int raw_score,
                                                        const double* weights,
                                                        const double* prior_deltas,
                                                        const double* sigmoids,
                                                        const double* member_scales,
                                                        int is_device,
                                                        int device_id,
                                                        void* cuda_stream,
                                                        int num_threads,
                                                        double* out);

/*!
 * \brief Compute per-member RF margin rescale factors for a requested iteration slice.
 *
 * When a strided ensemble contains RF (``average_output``) members whose tree weights were
 * pre-scaled by ``1 / member_num_trees[k]``, predicting a subset of iterations
 * ``[start_iteration, start_iteration + num_iteration)`` requires multiplying each RF member's
 * summed raw margin by ``member_num_trees[k] / used_trees[k]``. Non-RF members and unclipped
 * slices receive scale ``1.0``.
 *
 * \param member_num_trees Length-``num_members`` array of effective tree counts (>= 0)
 * \param member_is_rf Length-``num_members`` flags (non-zero if member ``k`` is RF / average_output)
 * \param num_members Number of members ``K`` (> 0)
 * \param start_iteration First iteration to include (values < 0 are clamped to 0)
 * \param num_iteration Number of iterations to include (<= 0 means through the end)
 * \param[out] out_scales Pre-allocated length-``num_members`` array of double scale factors
 * \param[out] out_any_scaled Optional flag set to 1 if any member scale differs from 1.0, else 0
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleComputeRFSliceScales(const int32_t* member_num_trees,
                                                      const int32_t* member_is_rf,
                                                      int32_t num_members,
                                                      int32_t start_iteration,
                                                      int32_t num_iteration,
                                                      double* out_scales,
                                                      int* out_any_scaled);

/*!
 * \brief Predict with a strided ensemble Booster on CUDA and fuse aggregation on device.
 *
 * Runs ``PredictCUDA`` for the strided ``K``-class booster into an on-device ``(nrow, K)``
 * buffer, executes ``EnsembleAggregatePredictionsCUDA`` on the same stream, and copies only
 * the reduced ``(nrow,)`` result (or ``(nrow, K)`` for ``agg_mode == 3``) back to host when
 * ``out_on_device == 0`` — avoiding any ``(nrow, K)`` PCIe transfer for aggregated predictions.
 *
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictEnsembleAggCUDA(BoosterHandle handle,
                                                       const void* data,
                                                       int data_type,
                                                       int64_t nrow,
                                                       int32_t ncol,
                                                       int64_t row_stride,
                                                       int64_t col_stride,
                                                       int data_on_device,
                                                       void* stream,
                                                       int start_iteration,
                                                       int num_iteration,
                                                       const char* parameter,
                                                       int deterministic,
                                                       int agg_mode,
                                                       int is_binary,
                                                       int raw_score,
                                                       const double* weights,
                                                       const double* prior_deltas,
                                                       const double* sigmoids,
                                                       int out_on_device,
                                                       double* out_result,
                                                       int64_t* out_len);

/*!
 * \brief Extended ``FLC_BoosterPredictEnsembleAggCUDA`` adding optional per-member margin scaling.
 *
 * When ``member_scales`` is non-NULL (length ``num_members`` host array of finite doubles),
 * each member's raw margin is scaled on device before adding ``prior_deltas``.
 *
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictEnsembleAggCUDAEx(BoosterHandle handle,
                                                         const void* data,
                                                         int data_type,
                                                         int64_t nrow,
                                                         int32_t ncol,
                                                         int64_t row_stride,
                                                         int64_t col_stride,
                                                         int data_on_device,
                                                         void* stream,
                                                         int start_iteration,
                                                         int num_iteration,
                                                         const char* parameter,
                                                         int deterministic,
                                                         int agg_mode,
                                                         int is_binary,
                                                         int raw_score,
                                                         const double* weights,
                                                         const double* prior_deltas,
                                                         const double* sigmoids,
                                                         const double* member_scales,
                                                         int out_on_device,
                                                         double* out_result,
                                                         int64_t* out_len);

/*!
 * \brief Predict with a strided ensemble Booster on Apple Silicon Metal and fuse aggregation natively.
 *
 * Runs ``PredictMetal`` for the strided ``K``-class booster (chunked for non-rank modes on large
 * matrices to bound scratch memory) and executes ``EnsembleAggregatePredictions`` directly on the
 * unified-memory raw margins, writing the reduced ``(nrow,)`` result (or ``(nrow, K)`` for
 * ``agg_mode == 3``) into ``out_result``. Requires a Metal build (``-DUSE_METAL=ON``).
 *
 * \param handle Handle of strided ``K``-class ensemble Booster
 * \param data Pointer to dense 2-D host matrix
 * \param data_type Element type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows (>= 0, <= INT32_MAX)
 * \param ncol Number of columns (>= 0)
 * \param is_row_major 1 for C-contiguous row-major, 0 for col-major
 * \param start_iteration Start iteration
 * \param num_iteration Number of iterations (<= 0 means all)
 * \param parameter Optional prediction parameter string (nullable)
 * \param deterministic Non-zero for bit-exact CPU parity in tree order
 * \param agg_mode 0=margin_mean, 1=prob_mean, 2=rank_mean, 3=members
 * \param is_binary 1 for binary/focal ensemble, 0 otherwise
 * \param raw_score 1 for raw margins, 0 for transformed probabilities
 * \param weights Optional length-``K`` member weights (NULL uses uniform ``1/K``)
 * \param prior_deltas Optional length-``K`` prior odds margin shifts (NULL uses ``0.0``)
 * \param sigmoids Optional length-``K`` per-member sigmoids (NULL uses ``1.0``)
 * \param member_scales Optional length-``K`` per-member raw-margin scales (NULL uses ``1.0``)
 * \param[out] out_result Pre-allocated output buffer of ``double``
 * \param[out] out_len Optional output receiving number of ``double`` elements written
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictEnsembleAggMetal(BoosterHandle handle,
                                                        const void* data,
                                                        int data_type,
                                                        int64_t nrow,
                                                        int32_t ncol,
                                                        int is_row_major,
                                                        int start_iteration,
                                                        int num_iteration,
                                                        const char* parameter,
                                                        int deterministic,
                                                        int agg_mode,
                                                        int is_binary,
                                                        int raw_score,
                                                        const double* weights,
                                                        const double* prior_deltas,
                                                        const double* sigmoids,
                                                        const double* member_scales,
                                                        double* out_result,
                                                        int64_t* out_len);

/*!
 * \brief Summarise binary labels for imbalance-aware ensembling.
 *
 * Computes the (optionally weighted) minority-class rate, which label is the minority, the adaptive
 * BalancedRUS/ROS "auto" ratio ``min(0.5, max(0.05, 5 * minority_rate))``, and whether imbalance-aware
 * ensemble families apply (``minority_rate < threshold``). Labels ``> 0`` are positive.
 *
 * \param labels Length-``num_data`` binary labels
 * \param weights Optional length-``num_data`` sample weights (nullable)
 * \param num_data Number of rows (>= 0)
 * \param threshold Imbalance threshold in (0, 0.5]
 * \param[out] out_minority_rate Optional minority-class share in [0, 0.5]
 * \param[out] out_minority_label Optional minority label (1 = positives are rarer, 0 = negatives)
 * \param[out] out_auto_ratio Optional adaptive minority:majority target ratio
 * \param[out] out_apply Optional flag: 1 when ``minority_rate < threshold``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleImbalanceProfile(const float* labels,
                                                  const float* weights,
                                                  int64_t num_data,
                                                  double threshold,
                                                  double* out_minority_rate,
                                                  int* out_minority_label,
                                                  double* out_auto_ratio,
                                                  int* out_apply);

/*!
 * \brief JSON catalog of the imbalance-aware ensemble families for a preset.
 *
 * Writes a JSON array; each entry is ``{"name": str, "params": {...}, "row_policy": int (RowMultPolicy),
 * "row_param": float (<= 0 = auto), "row_stochastic": bool, "tomek": bool, "num_boost_round": int,
 * "early_stopping_rounds": int}`` (``-1`` inherits the ensemble default). Each family pairs a tree type
 * (GBDT, Extra-Trees GBDT, RF, ERT) with one remedy (BalancedRUS, BalancedROS, Tomek-link cleaning,
 * focal loss or ``is_unbalance``). Train them as CV members of ``FLC_EnsembleTrainCUDAEx`` /
 * ``FLC_EnsembleTrainCPUEx`` (``member_fold_ids`` plus the family's row policy).
 *
 * \param preset "fast" (7 families), "standard" (15), "automl" (18), or "max"/"tabarena" (23)
 * \param buffer_len Size of ``out_str`` in bytes
 * \param[out] out_len Required size including the terminating NUL
 * \param[out] out_str Output buffer (written only when ``buffer_len >= *out_len``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleImbalancedFamilies(const char* preset,
                                                    int64_t buffer_len,
                                                    int64_t* out_len,
                                                    char* out_str);

/*!
 * \brief Unified JSON catalog of all diverse ensemble families (standard + oblique + optional imbalanced).
 *
 * Single C++ source of truth shared across all bindings.
 * \param task "binary", "regression", or "multiclass"
 * \param preset "fast", "standard", "automl", "max", or "tabarena"
 * \param has_categoricals Non-zero to include ``cat_random_search`` families
 * \param include_oblique Non-zero to include ``ObliquePool`` sparse oblique families
 * \param include_imbalanced Non-zero to append imbalance-aware families (binary only)
 * \param buffer_len Size of ``out_str`` in bytes
 * \param[out] out_len Required size including the terminating NUL
 * \param[out] out_str Output buffer (written only when ``buffer_len >= *out_len``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleDiverseFamilies(const char* task,
                                                 const char* preset,
                                                 int has_categoricals,
                                                 int include_oblique,
                                                 int include_imbalanced,
                                                 int64_t buffer_len,
                                                 int64_t* out_len,
                                                 char* out_str);

/*!
 * \brief Extended diverse ensemble catalog adding missing-value local_imputation families when ``na_rate >= 0.01``.
 */
FALCATA_C_EXPORT int FLC_EnsembleDiverseFamiliesEx(const char* task,
                                                   const char* preset,
                                                   int has_categoricals,
                                                   int include_oblique,
                                                   int include_imbalanced,
                                                   double na_rate,
                                                   int64_t buffer_len,
                                                   int64_t* out_len,
                                                   char* out_str);

/*!
 * \brief Native C++ catalog of optional piecewise-linear leaf GBDT (``linear_tree=true``) families.
 */
FALCATA_C_EXPORT int FLC_EnsembleLinearFamilies(const char* task,
                                                const char* preset,
                                                int n_orig_num,
                                                int64_t n_rows,
                                                double na_rate,
                                                int force,
                                                int64_t buffer_len,
                                                int64_t* out_len,
                                                char* out_str);

/*!
 * \brief Native C++ CV ensemble trainer for general GBDT/RF/DART members (including ``linear_tree=true``
 *        and ``objective=multiclass`` on both CUDA GPU and CPU) sharing one parent Dataset.
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainFoldMembers(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_fold_ids,
    const int* member_max_iterations,
    const int* member_early_stopping_rounds,
    const uint8_t* member_feature_masks,
    int mask_cols,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* fold_ids,
    int64_t fold_ids_len,
    int num_iterations,
    int early_stopping_rounds,
    int return_oof,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    double* out_oof_preds,
    int64_t oof_capacity,
    int64_t* out_total_trees,
    double* out_train_ms);

/*!
 * \brief Extended native C++ CV ensemble trainer with optional strictly nested per-fold ``CatCTRPool``
 *        fitting inside each outer CV fold.
 *
 * When ``raw_data != NULL`` (with ``num_cat_cols > 0``), each outer fold ``f`` fits its own
 * ``EmbeddedCatCTRPool`` exclusively on the ``K - 1`` training rows (``fold_ids[i] != f``) using
 * either Ordered Target Statistics (``ctr_inner_nfold == 0``; running causal prior for multiclass,
 * fold-training global prior for scalar targets) or deterministic inner ``K``-fold OOF
 * (``ctr_inner_nfold >= 2``), transforms fold ``f``'s validation rows with that fold's fitted pool,
 * builds fold-specific binned train/valid Datasets (preserving parent categorical features and
 * ``linear_tree`` raw storage), and embeds a clone of fold ``f``'s pool onto every returned
 * fold-``f`` Booster so inference runs natively on raw inputs.
 *
 * Note: CTR fitting is strictly isolated from outer validation fold ``f``. When
 * ``early_stopping_rounds > 0``, outer validation labels still select ``best_iteration``; pass
 * ``early_stopping_rounds == 0`` for full outer-label invariance. Nested mode rejects ranking/query
 * Datasets and supports at most 64 CTR targets (``num_class <= 64``).
 *
 * \param train_data Parent Dataset carrying labels, optional weights/init_score, and ``num_data``
 * \param base_parameters Base LightGBM/Falcata parameter string
 * \param num_members Number of ensemble members to train (> 0)
 * \param member_param_overrides Array of ``num_members`` per-member parameter override strings (nullable)
 * \param member_fold_ids Array of ``num_members`` outer fold IDs in ``[0, 255]`` (required >= 0 when nested CatCTR is active)
 * \param member_max_iterations Optional array of ``num_members`` per-member iteration caps (<= 0 uses ``num_iterations``)
 * \param member_early_stopping_rounds Optional array of ``num_members`` per-member early stopping rounds (< 0 uses ``early_stopping_rounds``)
 * \param member_feature_masks Optional row-major uint8 mask of shape ``(num_members, mask_cols)`` (nullable)
 * \param mask_cols Width of ``member_feature_masks`` (must equal ``raw_ncol`` when nested CatCTR is active, else ``train_data->num_total_features()``)
 * \param member_oof_groups Optional array of ``num_members`` OOF group indices in ``[0, num_oof_groups)`` (nullable; NULL implies 1 effective OOF group)
 * \param num_oof_groups Number of OOF groups (>= 1 when ``member_oof_groups != NULL``)
 * \param fold_ids Array of ``fold_ids_len`` uint8 outer fold IDs (required when nested CatCTR or ``return_oof`` is active)
 * \param fold_ids_len Length of ``fold_ids`` (must equal ``num_data`` when ``fold_ids != NULL``)
 * \param num_iterations Default maximum boosting iterations (> 0)
 * \param early_stopping_rounds Default early stopping rounds (<= 0 disables)
 * \param return_oof Non-zero to fill ``out_oof_preds`` with out-of-fold raw margins
 * \param raw_data Optional raw feature matrix of shape ``(raw_nrow, raw_ncol)`` in exact row order of ``train_data`` for nested per-fold CatCTR (NULL disables nested CatCTR)
 * \param raw_data_type Data type of ``raw_data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param raw_nrow Number of rows in ``raw_data`` (must equal ``train_data->num_data()`` when ``raw_data != NULL``)
 * \param raw_ncol Number of raw columns in ``raw_data`` (> 0 when ``raw_data != NULL``)
 * \param raw_is_row_major 1 if ``raw_data`` is row-major, 0 if column-major
 * \param cat_cols Array of ``num_cat_cols`` 0-based categorical column indices in ``[0, raw_ncol)`` (must be non-null and ``num_cat_cols > 0`` when ``raw_data != NULL``)
 * \param num_cat_cols Number of categorical columns (> 0 when ``raw_data != NULL``; 0 when ``raw_data == NULL``)
 * \param ctr_max_order Maximum CTR combination order: 0 (auto), 1 (1-way), or 2 (1-way + 2-way)
 * \param ctr_max_pairs Maximum 2-way categorical pairs (< 0 for auto)
 * \param ctr_pair_selection_mode 0 for supervised target-variance ranking, 1 for strictly label-independent unsupervised MI/joint-entropy ranking
 * \param ctr_priors Optional array of positive smoothing priors (nullable for auto/default)
 * \param ctr_num_priors Number of smoothing priors (< 0 for auto, 0 for default ``{1.0, 10.0}``)
 * \param ctr_inner_nfold 0 for Ordered Target Statistics, or ``2..255`` for inner K-fold OOF inside each outer fold (requires outer fold training size >= ``ctr_inner_nfold``)
 * \param ctr_n_perms Number of permutations for OTS when ``ctr_inner_nfold == 0`` (>= 1)
 * \param ctr_seed Deterministic RNG seed for inner folds / OTS permutations / pair subsampling
 * \param ctr_use_cuda Non-zero to use GPU segmented prefix scan on CUDA builds (applies when ``ctr_inner_nfold == 0``; inner K-fold OOF always runs on CPU)
 * \param ctr_gpu_device_id CUDA device ordinal when ``ctr_use_cuda != 0``
 * \param[out] out_boosters Output array of ``num_members`` newly allocated ``BoosterHandle``s (caller must free each with ``FLC_BoosterFree``)
 * \param[out] out_best_iterations Optional output array of ``num_members`` best iterations (nullable)
 * \param[out] out_oof_preds Optional row-major output buffer for OOF predictions with shape ``[row][group][class]`` (nullable)
 * \param oof_capacity Capacity of ``out_oof_preds`` in elements (must be >= ``num_data * eff_oof_groups * num_class`` when ``return_oof != 0`` and ``out_oof_preds != NULL``)
 * \param[out] out_total_trees Optional total trees trained across all members (nullable)
 * \param[out] out_train_ms Optional wall-clock elapsed time in milliseconds, including nested fold preprocessing (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainFoldMembersEx(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_fold_ids,
    const int* member_max_iterations,
    const int* member_early_stopping_rounds,
    const uint8_t* member_feature_masks,
    int mask_cols,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* fold_ids,
    int64_t fold_ids_len,
    int num_iterations,
    int early_stopping_rounds,
    int return_oof,
    const void* raw_data,
    int raw_data_type,
    int64_t raw_nrow,
    int32_t raw_ncol,
    int raw_is_row_major,
    const int32_t* cat_cols,
    int32_t num_cat_cols,
    int ctr_max_order,
    int ctr_max_pairs,
    int ctr_pair_selection_mode,
    const double* ctr_priors,
    int ctr_num_priors,
    int ctr_inner_nfold,
    int ctr_n_perms,
    uint64_t ctr_seed,
    int ctr_use_cuda,
    int ctr_gpu_device_id,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    double* out_oof_preds,
    int64_t oof_capacity,
    int64_t* out_total_trees,
    double* out_train_ms);

/*!
 * \brief Extended ``FLC_EnsembleTrainFoldMembersEx`` adding an optional native wall-clock time limit.
 *
 * Fairly slices remaining time across sequential members so earlier folds never starve later folds;
 * unstarted zero-tree CV members report NaN OOF entries.
 *
 * \param train_data Parent Dataset carrying labels, optional weights/init_score, and ``num_data``
 * \param base_parameters Base LightGBM/Falcata parameter string
 * \param num_members Number of ensemble members to train (> 0)
 * \param member_param_overrides Array of ``num_members`` per-member parameter override strings (nullable)
 * \param member_fold_ids Array of ``num_members`` outer fold IDs in ``[0, 255]``
 * \param member_max_iterations Optional array of ``num_members`` per-member iteration caps (<= 0 uses ``num_iterations``)
 * \param member_early_stopping_rounds Optional array of ``num_members`` per-member early stopping rounds (< 0 inherits)
 * \param member_feature_masks Optional row-major uint8 mask of shape ``(num_members, mask_cols)`` (nullable)
 * \param mask_cols Width of ``member_feature_masks``
 * \param member_oof_groups Optional array of ``num_members`` OOF group indices in ``[0, num_oof_groups)`` (nullable)
 * \param num_oof_groups Number of OOF groups (>= 1 when ``member_oof_groups != NULL``)
 * \param fold_ids Array of ``fold_ids_len`` uint8 outer fold IDs
 * \param fold_ids_len Length of ``fold_ids`` (must equal ``num_data`` when ``fold_ids != NULL``)
 * \param num_iterations Default maximum boosting iterations (> 0)
 * \param early_stopping_rounds Default early stopping rounds (<= 0 disables)
 * \param return_oof Non-zero to fill ``out_oof_preds`` with out-of-fold raw margins
 * \param raw_data Optional raw feature matrix for nested per-fold CatCTR (NULL disables nested CatCTR)
 * \param raw_data_type Data type of ``raw_data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param raw_nrow Number of rows in ``raw_data``
 * \param raw_ncol Number of raw columns in ``raw_data``
 * \param raw_is_row_major 1 if ``raw_data`` is row-major, 0 if column-major
 * \param cat_cols Array of ``num_cat_cols`` 0-based categorical column indices
 * \param num_cat_cols Number of categorical columns
 * \param ctr_max_order Maximum CTR combination order: 0 (auto), 1 (1-way), or 2 (1-way + 2-way)
 * \param ctr_max_pairs Maximum 2-way categorical pairs (< 0 for auto)
 * \param ctr_pair_selection_mode 0 for supervised target-variance ranking, 1 for unsupervised MI/joint-entropy
 * \param ctr_priors Optional array of positive smoothing priors (nullable for auto/default)
 * \param ctr_num_priors Number of smoothing priors (< 0 for auto, 0 for default ``{1.0, 10.0}``)
 * \param ctr_inner_nfold 0 for Ordered Target Statistics, or ``2..255`` for inner K-fold OOF
 * \param ctr_n_perms Number of permutations for OTS when ``ctr_inner_nfold == 0`` (>= 1)
 * \param ctr_seed Deterministic RNG seed for inner folds / OTS permutations / pair subsampling
 * \param ctr_use_cuda Non-zero to use GPU segmented prefix scan on CUDA builds
 * \param ctr_gpu_device_id CUDA device ordinal when ``ctr_use_cuda != 0``
 * \param time_limit_sec Wall-clock budget in seconds (``0`` = unlimited; must be finite and ``>= 0``).
 * \param[out] out_boosters Output array of ``num_members`` newly allocated ``BoosterHandle``s (caller frees with ``FLC_BoosterFree``)
 * \param[out] out_best_iterations Optional output array of ``num_members`` best iterations (nullable)
 * \param[out] out_oof_preds Optional row-major output buffer for OOF predictions with shape ``[row][group][class]`` (nullable)
 * \param oof_capacity Capacity of ``out_oof_preds`` in elements
 * \param[out] out_total_trees Optional total trees trained across all members (nullable)
 * \param[out] out_train_ms Optional wall-clock elapsed time in milliseconds (nullable)
 * \param[out] out_time_limit_reached Optional int receiving ``1`` if the deadline stopped training early, else ``0``.
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainFoldMembersEx2(
    DatasetHandle train_data,
    const char* base_parameters,
    int num_members,
    const char* const* member_param_overrides,
    const int* member_fold_ids,
    const int* member_max_iterations,
    const int* member_early_stopping_rounds,
    const uint8_t* member_feature_masks,
    int mask_cols,
    const int* member_oof_groups,
    int num_oof_groups,
    const uint8_t* fold_ids,
    int64_t fold_ids_len,
    int num_iterations,
    int early_stopping_rounds,
    int return_oof,
    const void* raw_data,
    int raw_data_type,
    int64_t raw_nrow,
    int32_t raw_ncol,
    int raw_is_row_major,
    const int32_t* cat_cols,
    int32_t num_cat_cols,
    int ctr_max_order,
    int ctr_max_pairs,
    int ctr_pair_selection_mode,
    const double* ctr_priors,
    int ctr_num_priors,
    int ctr_inner_nfold,
    int ctr_n_perms,
    uint64_t ctr_seed,
    int ctr_use_cuda,
    int ctr_gpu_device_id,
    double time_limit_sec,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    double* out_oof_preds,
    int64_t oof_capacity,
    int64_t* out_total_trees,
    double* out_train_ms,
    int* out_time_limit_reached);

/*!
 * \brief Return the diverse ensemble family catalog as JSON with native small-N adaptive scaling.
 *
 * When ``n_rows > 0`` and training fold size ``round(n_rows * (nfold - 1) / nfold) < 5000``,
 * scales ``min_data_in_leaf``, sets ``min_sum_hessian_in_leaf=1e-4``, bumps default GBDT boost rounds
 * and early stopping patience, and appends ``gbdt_small_n_fine``.
 */
FALCATA_C_EXPORT int FLC_EnsembleDiverseFamiliesAdaptive(const char* task,
                                                         const char* preset,
                                                         int has_categoricals,
                                                         int include_oblique,
                                                         int include_imbalanced,
                                                         double na_rate,
                                                         int64_t n_rows,
                                                         int nfold,
                                                         int64_t min_class_count,
                                                         int default_num_boost_round,
                                                         int default_early_stopping_rounds,
                                                         int64_t buffer_len,
                                                         int64_t* out_len,
                                                         char* out_str);

/*!
 * \brief Extended ``FLC_EnsembleDiverseFamiliesAdaptive`` adding selector-aware gating of top-tail ASL families.
 *
 * When ``include_imbalanced != 0``, top-tail Asymmetric Loss (ASL) families are included only when
 * ``selector`` exactly matches a PR-AUC selector (``"pr_auc_blend"``, ``"caruana_pr_auc"``,
 * ``"caruana_pr_auc_calibrated"``) or is NULL/empty; all other non-empty selector strings (e.g.,
 * ``"auc_blend"``, ``"roc_auc_optimal"``, ``"nn_logistic"``) omit ASL families to preserve
 * full-curve ROC-AUC and probability calibration.
 *
 * \param task Task name (``"binary"``, ``"regression"``, or ``"multiclass"``).
 * \param preset Preset name (``"fast"``, ``"standard"``, ``"automl"``, ``"max"``, or ``"tabarena"``).
 * \param has_categoricals Non-zero to include categorical-specialized families.
 * \param include_oblique Non-zero to include oblique projection families.
 * \param include_imbalanced Non-zero to append imbalance-aware families (binary only).
 * \param na_rate Observed missing-value rate in ``[0, 1]``.
 * \param n_rows Training row count for small-N adaptive scaling (``0`` disables scaling).
 * \param nfold Number of cross-validation folds.
 * \param min_class_count Smallest class count for leaf-size capping (``0`` if regression/unused).
 * \param default_num_boost_round Ensemble default boosting rounds.
 * \param default_early_stopping_rounds Ensemble default early stopping patience.
 * \param selector Optional selector name controlling ASL family gating (NULL or empty keeps ASL enabled).
 * \param buffer_len Capacity in bytes of ``out_str`` (pass ``0`` to query required size via ``out_len``).
 * \param[out] out_len Required byte length including trailing NUL terminator.
 * \param[out] out_str Optional caller-allocated buffer receiving the JSON catalog.
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleDiverseFamiliesAdaptiveEx(const char* task,
                                                           const char* preset,
                                                           int has_categoricals,
                                                           int include_oblique,
                                                           int include_imbalanced,
                                                           double na_rate,
                                                           int64_t n_rows,
                                                           int nfold,
                                                           int64_t min_class_count,
                                                           int default_num_boost_round,
                                                           int default_early_stopping_rounds,
                                                           const char* selector,
                                                           int64_t buffer_len,
                                                           int64_t* out_len,
                                                           char* out_str);

/*!
 * \brief Extended ``FLC_EnsembleDiverseFamiliesAdaptiveEx`` with backend-aware family filtering.
 *
 * When ``device_type`` resolves to ``"metal"``, filters out families whose parameters are not supported
 * by the native Metal tree learner (e.g., ``tree_growth="oblivious"``, non-``default_direction``
 * ``missing_value_policy``) so C, R, and Python callers receive an identical usable catalog.
 *
 * \param task Task name (``"binary"``, ``"regression"``, or ``"multiclass"``).
 * \param preset Preset name (``"fast"``, ``"standard"``, ``"automl"``, ``"max"``, or ``"tabarena"``).
 * \param has_categoricals Non-zero if the dataset contains categorical features.
 * \param include_oblique Non-zero to include oblique projection families.
 * \param include_imbalanced Non-zero to append imbalanced binary families.
 * \param na_rate Missing-value rate in ``[0, 1]``.
 * \param n_rows Training row count (``0`` disables small-N scaling).
 * \param nfold Cross-validation fold count.
 * \param min_class_count Smallest class count for leaf-size capping (``0`` if regression/unused).
 * \param default_num_boost_round Ensemble default boosting rounds.
 * \param default_early_stopping_rounds Ensemble default early stopping patience.
 * \param selector Optional selector name controlling ASL family gating (NULL or empty keeps ASL enabled).
 * \param device_type Optional target device type (``"cpu"``, ``"cuda"``, ``"gpu"``, ``"metal"``, ``"auto"``, or NULL/empty).
 * \param buffer_len Capacity in bytes of ``out_str`` (pass ``0`` to query required size via ``out_len``).
 * \param[out] out_len Required byte length including trailing NUL terminator.
 * \param[out] out_str Optional caller-allocated buffer receiving the JSON catalog.
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleDiverseFamiliesAdaptiveEx2(const char* task,
                                                            const char* preset,
                                                            int has_categoricals,
                                                            int include_oblique,
                                                            int include_imbalanced,
                                                            double na_rate,
                                                            int64_t n_rows,
                                                            int nfold,
                                                            int64_t min_class_count,
                                                            int default_num_boost_round,
                                                            int default_early_stopping_rounds,
                                                            const char* selector,
                                                            const char* device_type,
                                                            int64_t buffer_len,
                                                            int64_t* out_len,
                                                            char* out_str);

/*!
 * \brief Resolve and canonicalize a device type string (``"auto"`` -> ``"cuda"`` -> ``"metal"`` -> ``"cpu"``).
 *
 * Probes native CUDA and Metal runtime availability when ``device_type`` is ``"auto"`` (or NULL/empty),
 * returning the resolved lowercase backend string (``"cuda"``, ``"metal"``, or ``"cpu"``). Explicit
 * values (``"cpu"``, ``"cuda"``, ``"gpu"``, ``"metal"``) are validated and canonicalized to lowercase.
 *
 * \param device_type Requested device string (e.g. ``"auto"``, ``"cpu"``, ``"cuda"``, ``"gpu"``, ``"metal"``).
 * \param buffer_len Capacity in bytes of ``out_str`` (pass ``0`` to query required size via ``out_len``).
 * \param[out] out_len Required byte length including trailing NUL terminator.
 * \param[out] out_str Optional caller-allocated buffer receiving the resolved device string.
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_ResolveDeviceType(const char* device_type,
                                           int64_t buffer_len,
                                           int64_t* out_len,
                                           char* out_str);

/*!
 * \brief Resolve the effective training device for a single family/member parameter string.
 *
 * Resolves ``requested_device`` (including ``"auto"``) via ``FLC_ResolveDeviceType`` and, when the
 * resolved backend is ``"metal"``, routes specs using Metal-unsupported options (such as
 * ``linear_tree=true``, ``split_axis=sparse_oblique``, ``tree_growth=oblivious``, or
 * ``missing_value_policy=local_imputation``) cleanly to ``"cpu"``.
 *
 * \param requested_device Requested ensemble device type (e.g. ``"auto"``, ``"metal"``, ``"cuda"``, ``"cpu"``).
 * \param spec_params Parameter string (key=value whitespace-separated) for the candidate spec (may be NULL/empty).
 * \param buffer_len Capacity in bytes of ``out_str`` (pass ``0`` to query required size via ``out_len``).
 * \param[out] out_len Required byte length including trailing NUL terminator.
 * \param[out] out_str Optional caller-allocated buffer receiving the resolved per-spec device string.
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleResolveSpecDevice(const char* requested_device,
                                                   const char* spec_params,
                                                   int64_t buffer_len,
                                                   int64_t* out_len,
                                                   char* out_str);

/*!
 * \brief Compute the adaptive histogram bin budget (``max_bin``) for a diverse ensemble dataset.
 *
 * On CPU (``is_cuda == 0``), returns 1023 for compact tables (``1 <= n_features <= 24`` and
 * ``1000 <= n_rows <= 200000``), 511 for medium-width tables (``1 <= n_features <= 96`` and
 * ``2000 <= n_rows <= 200000``), and 255 otherwise. On CUDA (``is_cuda != 0``), returns 1023
 * for compact tables (``1 <= n_features <= 24`` and ``1000 <= n_rows <= 10000``), 511 for
 * medium tables (``1 <= n_features <= 96`` and ``2000 <= n_rows <= 60000``), and 255 otherwise.
 */
FALCATA_C_EXPORT int FLC_EnsembleAutoMaxBin(int64_t n_rows, int n_features, int is_cuda, int* out_max_bin);

/*!
 * \brief Device-aware adaptive histogram bin budget (``max_bin``) for a diverse ensemble dataset.
 *
 * Extends ``FLC_EnsembleAutoMaxBin`` to accept ``device_type`` (``"cpu"``, ``"cuda"``, ``"gpu"``,
 * ``"metal"``, or ``"auto"``). On ``"metal"``, keeps ``max_bin = 255`` so numerical features stay on
 * 8-bit Metal GPU histogram kernels instead of falling back to CPU wide-feature histograms.
 *
 * \param n_rows Training row count (>= 0).
 * \param n_features Training feature count (>= 0).
 * \param device_type Target device type string (NULL/empty defaults to ``"cpu"``).
 * \param[out] out_max_bin Output recommended ``max_bin`` value.
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleAutoMaxBinEx(int64_t n_rows,
                                              int n_features,
                                              const char* device_type,
                                              int* out_max_bin);

/*!
 * \brief Resolve ``nfold="auto"`` for a diverse ensemble given preset, row count, and rarest class count.
 *
 * Requires ``n_rows >= 2`` and ``0 <= min_class_count <= n_rows`` (use ``0`` for regression).
 * Uses 8-fold CV for ``standard``/``automl``/``max``/``tabarena`` presets when ``40 <= n_rows <= 250000``
 * and ``min_class_count == 0 || min_class_count >= 250`` (requiring at least ~31 minority samples per
 * validation fold on classification tasks), and for ``fast`` regression (``min_class_count == 0``) when
 * ``40 <= n_rows <= 3000``; otherwise uses 5-fold CV, clamped to ``min(target, n_rows)`` and
 * ``max(2, min(target, min_class_count))`` when ``min_class_count > 0``.
 */
FALCATA_C_EXPORT int FLC_EnsembleAutoNFold(const char* preset,
                                           int64_t n_rows,
                                           int64_t min_class_count,
                                           int* out_nfold);

/*!
 * \brief Resolve ``n_repeats="auto"`` for small-N repeated CV bagging.
 *
 * Returns ``3`` for ``standard``/``automl`` presets when ``n_rows <= 1000``, ``2`` when
 * ``1000 < n_rows <= 3000``, ``2`` for ``max``/``tabarena`` presets when ``n_rows <= 2000``,
 * and ``1`` otherwise (or when ``preset == "fast"`` or ``n_rows < 2 * nfold``).
 *
 * \param preset Ensemble preset name (``"fast"``, ``"standard"``, ``"automl"``, ``"max"``, or ``"tabarena"``).
 * \param n_rows Number of training rows (must be ``>= 2``).
 * \param nfold Number of cross-validation folds (must be ``>= 2``).
 * \param[out] out_n_repeats Resolved number of CV repeats.
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleAutoNRepeats(const char* preset,
                                              int64_t n_rows,
                                              int nfold,
                                              int* out_n_repeats);

/*!
 * \brief Build ``n_repeats`` deterministic cross-validation fold-ID arrays in one native C++ call.
 *
 * Repeat ``r`` in ``[0, n_repeats)`` uses seed ``seed + r * 7919`` and writes ``num_data`` fold IDs
 * in ``[0, nfold)`` to row ``r`` of the contiguous ``(n_repeats, num_data)`` output buffer. Repeat 0
 * is bit-identical to ``FLC_BuildFoldIds(..., shuffle=1, seed=seed)``.
 *
 * \param num_data Number of rows (must be ``>= nfold``).
 * \param nfold Number of folds (must be ``>= 2``).
 * \param n_repeats Number of repeats (must be in ``[1, 100]``).
 * \param mode Split mode: ``0`` = KFold, ``1`` = StratifiedKFold (requires ``labels``), ``2`` = GroupKFold (requires ``groups``).
 * \param seed Base RNG seed.
 * \param labels Optional length-``num_data`` class labels for ``mode == 1`` (nullable otherwise).
 * \param groups Optional length-``num_data`` group IDs for ``mode == 2`` (nullable otherwise).
 * \param[out] out_fold_ids Caller-allocated int32 buffer of length ``n_repeats * num_data``.
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleRepeatedFoldIds(int64_t num_data,
                                                 int32_t nfold,
                                                 int32_t n_repeats,
                                                 int mode,
                                                 uint64_t seed,
                                                 const double* labels,
                                                 const int64_t* groups,
                                                 int32_t* out_fold_ids);

/*!
 * \brief Compute a native binary feature keep mask over a constructed Dataset, pruning constant/trivial
 *        features and features whose missing rate is ``>= max_missing_rate``.
 *
 * Handles both ``MissingType::NaN`` (counting the NaN bin for numerical features and bin 0—missing or
 * rare unbinned categories—for categorical features) and ``MissingType::Zero`` (counting the default
 * zero bin when ``zero_as_missing=true``), and inspects actual bin values so constant columns inside
 * Dataset subsets sharing a parent bin mapper are also detected.
 *
 * \param handle Constructed Dataset handle.
 * \param max_missing_rate Maximum tolerated missing rate in ``(0, 1]`` (features at or above are pruned).
 * \param min_keep_features Minimum number of features guaranteed to remain kept (``>= 0``, clamped to ``limit``).
 * \param feature_limit Optional prefix length of raw features to inspect (``0`` inspects all features; features at indices ``>= feature_limit`` are always kept).
 * \param[out] out_mask Caller-allocated uint8 array of length ``num_total_features`` (1 = keep, 0 = prune).
 * \param[out] out_num_pruned Optional output count of active (non-prefiltered) features newly pruned in ``[0, limit)`` (nullable).
 * \param[out] out_pruned_ratio Optional output fraction of active features in ``[0, limit)`` newly pruned (nullable).
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleSparseFeatureMask(DatasetHandle handle,
                                                   double max_missing_rate,
                                                   int min_keep_features,
                                                   int feature_limit,
                                                   uint8_t* out_mask,
                                                   int* out_num_pruned,
                                                   double* out_pruned_ratio);

/*!
 * \brief Extended native sparse + 2-fold OOF 1-feature histogram-gain feature mask over a constructed Dataset.
 *
 * Prunes constant/trivial columns, columns with missing rate ``>= max_missing_rate``, and (when ``labels`` is
 * non-null, ``num_data >= 100``, and ``gain_missing_threshold < max_missing_rate``) sparse columns with missing rate
 * in ``[gain_missing_threshold, max_missing_rate)`` whose 2-fold out-of-sample 1-feature histogram gain is
 * ``<= min_oof_gain``.
 *
 * \param handle Constructed Dataset handle.
 * \param max_missing_rate Maximum tolerated missing rate in ``(0, 1]`` (features at or above are pruned).
 * \param gain_missing_threshold Minimum missing rate in ``[0, 1]`` at which 2-fold OOF gain screening applies.
 * \param min_oof_gain Minimum normalized OOF variance/Brier reduction required to retain a sparse column (``>= 0``).
 * \param labels Optional float32 label array of length ``num_data`` (nullable to disable gain screening).
 * \param num_classes Number of classes (1 for binary/regression, ``2..64`` for multiclass).
 * \param min_keep_features Minimum number of features guaranteed to remain kept (``>= 0``, clamped to ``limit``).
 * \param feature_limit Optional prefix length of raw features to inspect (``0`` inspects all features).
 * \param[out] out_mask Caller-allocated uint8 array of length ``num_total_features`` (1 = keep, 0 = prune).
 * \param[out] out_num_pruned Optional output count of active features newly pruned (nullable).
 * \param[out] out_pruned_ratio Optional output fraction of active features newly pruned (nullable).
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleSparseFeatureMaskEx(DatasetHandle handle,
                                                     double max_missing_rate,
                                                     double gain_missing_threshold,
                                                     double min_oof_gain,
                                                     const float* labels,
                                                     int num_classes,
                                                     int min_keep_features,
                                                     int feature_limit,
                                                     uint8_t* out_mask,
                                                     int* out_num_pruned,
                                                     double* out_pruned_ratio);

/*!
 * \brief Return native C++ JSON catalog of family-masked sparse-pruned GBDT families.
 *
 * \param task Ensemble task (``"binary"``, ``"regression"``, or ``"multiclass"``).
 * \param preset Ensemble preset (``"fast"``, ``"standard"``, ``"automl"``, ``"max"``, or ``"tabarena"``).
 * \param include_imbalanced Non-zero to also include ``gbdt_imb_sparse_reg`` and (for standard+)
 *                           ``oblivious_sparse_pruned`` (requires ``task == "binary"``).
 * \param n_rows Training row count for optional small-N leaf scaling (``0`` disables scaling).
 * \param nfold Cross-validation fold count used for small-N scaling.
 * \param min_class_count Rarest class count for small-N leaf cap (``0`` for regression).
 * \param default_num_boost_round Ensemble default boosting rounds (must be ``> 0``).
 * \param default_early_stopping_rounds Ensemble default early-stopping patience.
 * \param buffer_len Output buffer capacity in bytes (0 to query required length).
 * \param[out] out_len Required byte length including trailing NUL terminator.
 * \param[out] out_str Output UTF-8 JSON buffer (nullable when querying length).
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleSparsePrunedFamilies(const char* task,
                                                      const char* preset,
                                                      int include_imbalanced,
                                                      int64_t n_rows,
                                                      int nfold,
                                                      int64_t min_class_count,
                                                      int default_num_boost_round,
                                                      int default_early_stopping_rounds,
                                                      int64_t buffer_len,
                                                      int64_t* out_len,
                                                      char* out_str);

/*!
 * \brief Device-aware extension of ``FLC_EnsembleSparsePrunedFamilies`` filtering unsupported families
 *        (e.g., oblivious trees on ``"metal"``) in the C++ core.
 *
 * \param task Ensemble task (``"binary"``, ``"regression"``, or ``"multiclass"``).
 * \param preset Ensemble preset (``"fast"``, ``"standard"``, ``"automl"``, ``"max"``, or ``"tabarena"``).
 * \param include_imbalanced Non-zero to also include imbalanced sparse-pruned families (requires ``task == "binary"``).
 * \param n_rows Training row count for optional small-N leaf scaling (``0`` disables scaling).
 * \param nfold Cross-validation fold count used for small-N scaling.
 * \param min_class_count Rarest class count for small-N leaf cap (``0`` for regression).
 * \param default_num_boost_round Ensemble default boosting rounds (must be ``> 0``).
 * \param default_early_stopping_rounds Ensemble default early-stopping patience.
 * \param device_type Target device type (``"cpu"``, ``"cuda"``, ``"gpu"``, ``"metal"``, ``"auto"``, or NULL/empty).
 * \param buffer_len Output buffer capacity in bytes (0 to query required length).
 * \param[out] out_len Required byte length including trailing NUL terminator.
 * \param[out] out_str Output UTF-8 JSON buffer (nullable when querying length).
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleSparsePrunedFamiliesEx(const char* task,
                                                        const char* preset,
                                                        int include_imbalanced,
                                                        int64_t n_rows,
                                                        int nfold,
                                                        int64_t min_class_count,
                                                        int default_num_boost_round,
                                                        int default_early_stopping_rounds,
                                                        const char* device_type,
                                                        int64_t buffer_len,
                                                        int64_t* out_len,
                                                        char* out_str);

/*!
 * \brief Return native C++ JSON catalog of interaction-masked (raw + CTR + group-by) GBDT families.
 *
 * Allows ``DiverseEnsemble`` to train clean raw-feature regularized families on the exact same
 * shared ``Dataset`` whenever ``FeaturePool`` generates synthetic pairwise interactions, letting
 * the OOF selector prune synthetic interactions cleanly when they overfit small or noisy tables.
 * Callers enforcing ``"mask_interactions":true`` should zero feature-mask positions
 * ``[n_after_ctr, n_after_ctr + num_interactions)`` while keeping raw, CatCTR, group-by,
 * frequency, row-stats, and SVD columns enabled.
 *
 * \param task Task name (``"binary"``, ``"regression"``, or ``"multiclass"``).
 * \param preset Preset name (``"fast"``, ``"standard"``, ``"automl"``, ``"max"``, or ``"tabarena"``).
 * \param n_rows Training row count (0 disables small-N scaling).
 * \param nfold Cross-validation fold count.
 * \param min_class_count Minority class sample count (0 for regression).
 * \param default_num_boost_round Default boosting round budget.
 * \param default_early_stopping_rounds Default early-stopping patience.
 * \param buffer_len Output buffer capacity in bytes (0 to query required length).
 * \param[out] out_len Required byte length including trailing NUL terminator.
 * \param[out] out_str Output UTF-8 JSON buffer (nullable when querying length).
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleNoInteractionFamilies(const char* task,
                                                       const char* preset,
                                                       int64_t n_rows,
                                                       int nfold,
                                                       int64_t min_class_count,
                                                       int default_num_boost_round,
                                                       int default_early_stopping_rounds,
                                                       int64_t buffer_len,
                                                       int64_t* out_len,
                                                       char* out_str);

/*!
 * \brief Device-aware extension of ``FLC_EnsembleNoInteractionFamilies`` filtering unsupported families
 *        for the resolved target device in the C++ core.
 *
 * \param task Task name (``"binary"``, ``"regression"``, or ``"multiclass"``).
 * \param preset Preset name (``"fast"``, ``"standard"``, ``"automl"``, ``"max"``, or ``"tabarena"``).
 * \param n_rows Training row count (0 disables small-N scaling).
 * \param nfold Cross-validation fold count.
 * \param min_class_count Minority class sample count (0 for regression).
 * \param default_num_boost_round Default boosting round budget.
 * \param default_early_stopping_rounds Default early-stopping patience.
 * \param device_type Target device type (``"cpu"``, ``"cuda"``, ``"gpu"``, ``"metal"``, ``"auto"``, or NULL/empty).
 * \param buffer_len Output buffer capacity in bytes (0 to query required length).
 * \param[out] out_len Required byte length including trailing NUL terminator.
 * \param[out] out_str Output UTF-8 JSON buffer (nullable when querying length).
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleNoInteractionFamiliesEx(const char* task,
                                                         const char* preset,
                                                         int64_t n_rows,
                                                         int nfold,
                                                         int64_t min_class_count,
                                                         int default_num_boost_round,
                                                         int default_early_stopping_rounds,
                                                         const char* device_type,
                                                         int64_t buffer_len,
                                                         int64_t* out_len,
                                                         char* out_str);

/*!
 * \brief Return native C++ JSON catalog of in-tree GPU/CPU supervised MHLD sparse oblique GBDT families.
 *
 * Auto-enables on numeric-only datasets (``has_categoricals == 0`` and ``2 <= n_orig_num <= 64``) for
 * ``standard`` (``100 <= n_rows <= 15000``) and ``automl``/``max``/``tabarena`` (``100 <= n_rows <= 30000``)
 * with ``num_class <= 16``, or whenever ``force != 0`` (provided ``has_categoricals == 0`` and
 * ``n_orig_num >= 2``). Families use ``split_axis="sparse_oblique"`` with ``sparse_oblique_split_mode="adaptive"``
 * and merge directly with axis-aligned trees into one native ``Booster`` (note: sparse-oblique trees
 * support CUDA and CPU training, while inference routes to CPU automatically via ``device=None``).
 * Pass ``nfold < 2`` (e.g. ``0``) to disable small-N leaf scaling while retaining row-count eligibility.
 *
 * \param task Task name (``"binary"``, ``"regression"``, or ``"multiclass"``).
 * \param preset Preset name (``"fast"``, ``"standard"``, ``"automl"``, ``"max"``, or ``"tabarena"``).
 * \param has_categoricals Non-zero if any categorical column remains (returns ``"[]"`` when non-zero).
 * \param n_orig_num Number of original numeric features (including promoted binary indicators).
 * \param n_rows Training row count (0 disables small-N scaling).
 * \param num_class Number of target classes (1 for binary/regression).
 * \param nfold Cross-validation fold count.
 * \param min_class_count Minority class sample count (0 for regression).
 * \param default_num_boost_round Default boosting round budget.
 * \param default_early_stopping_rounds Default early-stopping patience.
 * \param force Non-zero to bypass preset/size auto-gating (still requires numeric-only ``n_orig_num >= 2``).
 * \param buffer_len Output buffer capacity in bytes (0 to query required length).
 * \param[out] out_len Required byte length including trailing NUL terminator.
 * \param[out] out_str Output UTF-8 JSON buffer (nullable when querying length).
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleSparseObliqueFamilies(const char* task,
                                                       const char* preset,
                                                       int has_categoricals,
                                                       int n_orig_num,
                                                       int64_t n_rows,
                                                       int num_class,
                                                       int nfold,
                                                       int64_t min_class_count,
                                                       int default_num_boost_round,
                                                       int default_early_stopping_rounds,
                                                       int force,
                                                       int64_t buffer_len,
                                                       int64_t* out_len,
                                                       char* out_str);

/*!
 * \brief Query the native C++ JSON catalog of TabM-mini neural tabular zoo configurations.
 *
 * Always emits the baseline ``tabm_neural`` config using the caller's ``default_k_members``,
 * ``default_hidden_dim``, and ``default_max_epochs``. On ``preset="max"`` / ``"tabarena"``
 * when those defaults are not overridden, expands to a budget-aware multi-config zoo:
 * adds ``tabm_regularized`` on CUDA or on CPU when ``n_rows <= 2000``, and adds
 * ``tabm_wide`` on CUDA for smooth regression (``n_rows <= 50000``, ``n_num + n_cat <= 250``)
 * and compact classification (``n_rows <= 25000``, ``n_num + n_cat <= 120``).
 *
 * \param task ``"binary"``, ``"regression"``, or ``"multiclass"``.
 * \param preset ``"fast"``, ``"standard"``, ``"automl"``, ``"max"``, or ``"tabarena"``.
 * \param n_rows Number of training rows (>= 0).
 * \param n_num Number of numeric input columns (>= 0).
 * \param n_cat Number of categorical input columns (>= 0).
 * \param is_cuda Non-zero when training on CUDA.
 * \param default_k_members Default BatchEnsemble member count in [1, 16].
 * \param default_hidden_dim Default hidden width (0 = auto, or [16, 512]).
 * \param default_max_epochs Default max epochs in [1, 1000].
 * \param buffer_len Output buffer capacity in bytes (0 to query required length).
 * \param[out] out_len Required byte length including trailing NUL terminator.
 * \param[out] out_str Output UTF-8 JSON buffer (nullable when querying length).
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_EnsembleNeuralConfigs(const char* task,
                                               const char* preset,
                                               int64_t n_rows,
                                               int n_num,
                                               int n_cat,
                                               int is_cuda,
                                               int default_k_members,
                                               int default_hidden_dim,
                                               int default_max_epochs,
                                               int64_t buffer_len,
                                               int64_t* out_len,
                                               char* out_str);

/*!
 * \brief Profile a continuous regression target for skewness, scale, and non-negativity.
 *
 * Computes exact sample minimum, third-moment skewness, robust scale-adaptive Huber threshold
 * (``max(1e-6, 1.345 * MAD(y) / 0.6745)`` falling back to ``max(1e-6, 1.35 * std(y))`` when
 * MAD is zero, or ``1.0`` for empty/constant targets), and recommendations for ``log1p``
 * target-transformed families (``y_min >= 0 && y_max > y_min && skew > 1.0 && n_rows >= 30``)
 * and Huber-loss families (``|skew| > 1.5 && y_max > y_min && n_rows >= 30``).
 */
FALCATA_C_EXPORT int FLC_RegressionTargetProfile(const float* y,
                                                 int64_t n_rows,
                                                 double* out_y_min,
                                                 double* out_skewness,
                                                 double* out_huber_alpha,
                                                 int* out_recommend_log1p,
                                                 int* out_recommend_huber);

/*!
 * \brief Return native C++ JSON catalog of skewed-target regression families (Huber and/or ``log1p`` GBDT).
 */
FALCATA_C_EXPORT int FLC_EnsembleSkewedRegressionFamilies(const char* preset,
                                                          int recommend_huber,
                                                          int recommend_log1p,
                                                          int include_oblique,
                                                          double huber_alpha,
                                                          int default_num_boost_round,
                                                          int default_early_stopping_rounds,
                                                          int64_t buffer_len,
                                                          int64_t* out_len,
                                                          char* out_str);

/*!
 * \brief Compute CV-clean Duan's smearing inversion for a ``log1p``-trained regression family.
 *
 * Given ``y_log[i] = log1p(y[i])`` and out-of-fold log-scale predictions ``z_log_oof[i]``,
 * computes leak-free leave-one-fold-out smearing factors and exponent clamp bounds strictly
 * from complementary folds (``j: fold_ids[j] != fold_ids[i]``), writing
 * ``out_oof_inverted[i] = exp(clamp(z_log_oof[i], z_lo_f, z_hi_f)) * s_f - 1.0``,
 * alongside the global test-time smearing factor and safe test-time clamp bounds.
 * Requires ``2 <= nfold <= min(256, n_rows)`` and every fold ``0..nfold-1`` populated.
 */
FALCATA_C_EXPORT int FLC_ComputeDuanSmearing(const double* y_log,
                                             const double* z_log_oof,
                                             const uint8_t* fold_ids,
                                             int64_t n_rows,
                                             int nfold,
                                             double* out_global_smearing,
                                             double* out_oof_inverted,
                                             double* out_z_min_clamp,
                                             double* out_z_max_clamp);

/*!
 * \brief Apply a fixed target transform for a robust regression candidate.
 *
 * ``"asinh"`` with ``params = {scale}`` gives ``asinh(y / scale)``; ``"clip"`` with
 * ``params = {lo, hi}`` gives ``min(max(y, lo), hi)``. ``"clip_excess"`` with ``params = {c}`` stands for two
 * targets and gives the first one, ``a = min(max(y, -c), c)``; the second one is ``y - a``. ``c`` is rounded to
 * float32, the precision of labels. All of them accept targets of any sign.
 *
 * \param transform            ``"asinh"``, ``"clip"`` or ``"clip_excess"`` (``"none"`` copies ``y``)
 * \param params               Transform parameters: a finite scale > 0, finite bounds with ``lo < hi``, or a finite
 *                             threshold > 0
 * \param num_params           Length of ``params`` (1 for asinh and clip_excess, 2 for clip, 0 for none)
 * \param y                    Finite targets, length ``n_rows``
 * \param n_rows               Number of rows; 0 only checks ``transform`` and ``params``
 * \param[out] out_transformed Transformed targets, length ``n_rows`` (may alias ``y``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTransformTarget(const char* transform,
                                                 const double* params,
                                                 int num_params,
                                                 const double* y,
                                                 int64_t n_rows,
                                                 double* out_transformed);

/*!
 * \brief Calibrate out-of-fold predictions of a transformed target against the original target.
 *
 * Fits the weighted least-squares line ``y ~ slope * z + intercept``. A transformed prediction is not
 * inverted: ``sinh`` of a predicted mean of ``asinh(y)`` is not the mean of ``y``, and clipping has no
 * inverse. Row ``i`` of ``out_oof_calibrated`` uses a line fitted only on rows of the other folds.
 * ``out_slope`` and ``out_intercept`` are fitted on all rows and are the values to use on new data.
 * The slope is never negative: a constant or anti-correlated prediction calibrates to the mean of ``y``.
 * A standard deviation below ``1e-12`` times the mean counts as constant. Values too large to fit a line
 * in double precision are an error.
 *
 * \param y                       Original targets, length ``n_rows``
 * \param z_oof                   Out-of-fold predictions on the transformed scale, length ``n_rows``
 * \param weights                 Optional row weights >= 0 (may be nullptr)
 * \param fold_ids                Fold of each row in ``[0, nfold)``; every fold needs at least one row
 * \param n_rows                  Number of rows
 * \param nfold                   Number of folds in ``[2, min(256, n_rows)]``
 * \param[out] out_slope          Slope fitted on all rows
 * \param[out] out_intercept      Intercept fitted on all rows
 * \param[out] out_oof_calibrated Cross-fitted predictions in original target units, length ``n_rows``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleCalibrateTransformedOOF(const double* y,
                                                         const double* z_oof,
                                                         const float* weights,
                                                         const uint8_t* fold_ids,
                                                         int64_t n_rows,
                                                         int nfold,
                                                         double* out_slope,
                                                         double* out_intercept,
                                                         double* out_oof_calibrated);

/*!
 * \brief Compose ``num_arrays`` uint8 row-multiplicity vectors via saturating multiplication.
 *
 * Computes ``out[i] = min(255, prod_k arrays[k][i])`` in a single OpenMP pass.
 *
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ComposeRowMult(int num_arrays,
                                        const uint8_t* const* arrays,
                                        int64_t num_data,
                                        uint8_t* out,
                                        int num_threads);

/*!
 * \brief Recalibrate binary predictions trained under a resampled prior back to ``true_prior``.
 *
 * Implements Elkan (2001): ``delta = log(odds(true_prior) / odds(train_prior))``.
 * When ``is_raw_score != 0``, writes ``preds[i] + delta``; otherwise clips probabilities to
 * ``[1e-15, 1 - 1e-15]``, shifts log-odds by ``delta``, and applies a numerically stable sigmoid.
 *
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RecalibratePrior(const double* preds,
                                          int64_t n,
                                          double true_prior,
                                          double train_prior,
                                          int is_raw_score,
                                          double* out,
                                          int num_threads);

/*!
 * \brief Whether the native CUDA predictor can run here.
 * \param[out] out 1 for a CUDA build on a machine with the NVIDIA driver and at least one CUDA device, else 0
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_HasCUDAPredictor(int* out);

/*!
 * \brief What ``Booster.predict(device=None)`` weighs before it sends a host array to the CUDA predictor.
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iteration for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction (``gpu_device_id``)
 * \param what Which values to compute (a bit mask): 1 the split nodes (no CUDA call), 2 the device state (the only
 *        part that touches the CUDA runtime); values not asked for are -1, -1 and 0
 * \param[out] out_values Three values:
 *   - the split nodes one row passes, summed over the trees of the iteration range (per tree: the training rows
 *     through its split nodes over the rows at its root; the mean leaf depth for a tree saved without row counts);
 *   - the free memory of the CUDA device the prediction would use, in bytes; -1 when the CUDA predictor cannot run
 *     here or the device cannot be queried (an invalid ``gpu_device_id``, an exclusive-mode device in use, no memory
 *     for a context): never an error, and no CUDA error is left behind;
 *   - 1 when this booster keeps a packed copy of its model on that device, else 0
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCUDAPredictCostInputs(BoosterHandle handle,
                                                        int start_iteration,
                                                        int num_iteration,
                                                        const char* parameter,
                                                        int what,
                                                        double* out_values);

/*!
 * \brief Check if the native Apple Silicon Metal predictor is available in this build and host.
 * \param[out] out 1 if Metal predictor is available, 0 otherwise
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_HasMetalPredictor(int* out);

/*!
 * \brief Choose CPU vs Metal predictor for a host dense matrix using Falcata's native Metal cost model.
 * \param handle Handle of booster
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of columns (>= 0)
 * \param in_itemsize Input element size in bytes (4 for float32, 8 for float64)
 * \param predict_type Prediction type (C_API_PREDICT_NORMAL, _RAW_SCORE, _LEAF_INDEX, _CONTRIB, _INTERACTIONS)
 * \param start_iteration Start iteration
 * \param num_iteration Number of iterations (<= 0 means all)
 * \param[out] out_use_metal Receives 1 if the native Metal predictor is chosen, else 0
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterChoosePredictDeviceMetal(BoosterHandle handle,
                                                         int64_t nrow,
                                                         int32_t ncol,
                                                         int in_itemsize,
                                                         int predict_type,
                                                         int start_iteration,
                                                         int num_iteration,
                                                         int* out_use_metal);

/*!
 * \brief Make prediction for a new dataset using the native Apple Silicon Metal predictor.
 * \param handle Handle of booster
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows
 * \param ncol Number of features
 * \param is_row_major 1 for row-major, 0 for column-major
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iteration for prediction, <= 0 means no limit
 * \param parameter Additional parameters for prediction, e.g. ``pred_early_stop=true``
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMatMetal(BoosterHandle handle,
                                                   const void* data,
                                                   int data_type,
                                                   int32_t nrow,
                                                   int32_t ncol,
                                                   int is_row_major,
                                                   int predict_type,
                                                   int start_iteration,
                                                   int num_iteration,
                                                   const char* parameter,
                                                   int64_t* out_len,
                                                   double* out_result);

/*!
 * \brief Predict leaf indices directly into a native ``int32_t`` output array on Apple Silicon Metal.
 *
 * Avoids float64 conversion and halves output memory bandwidth relative to
 * ``FLC_BoosterPredictForMatMetal(..., C_API_PREDICT_LEAF_INDEX, ...)``.
 *
 * \param handle Handle of booster
 * \param data Pointer to dense input matrix
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows
 * \param ncol Number of features
 * \param is_row_major 1 for row-major, 0 for column-major
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param parameter Additional parameters for prediction
 * \param[out] out_len Number of ``int32_t`` elements written to ``out_result``
 * \param[out] out_result Caller-allocated ``int32_t`` array receiving leaf indices
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictLeafForMatMetal(BoosterHandle handle,
                                                       const void* data,
                                                       int data_type,
                                                       int32_t nrow,
                                                       int32_t ncol,
                                                       int is_row_major,
                                                       int start_iteration,
                                                       int num_iteration,
                                                       const char* parameter,
                                                       int64_t* out_len,
                                                       int32_t* out_result);

/*!
 * \brief Make prediction for a CSR sparse matrix using the native Apple Silicon Metal predictor.
 * \param handle Handle of booster
 * \param indptr Pointer to row headers
 * \param indptr_type Type of ``indptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nindptr Number of rows in the matrix + 1
 * \param nelem Number of nonzero elements in the matrix
 * \param num_col Number of columns
 * \param predict_type What should be predicted (``C_API_PREDICT_NORMAL``, ``_RAW_SCORE``, ``_LEAF_INDEX``, ``_CONTRIB``)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param parameter Additional parameters for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForCSRMetal(BoosterHandle handle,
                                                   const void* indptr,
                                                   int indptr_type,
                                                   const int32_t* indices,
                                                   const void* data,
                                                   int data_type,
                                                   int64_t nindptr,
                                                   int64_t nelem,
                                                   int64_t num_col,
                                                   int predict_type,
                                                   int start_iteration,
                                                   int num_iteration,
                                                   const char* parameter,
                                                   int64_t* out_len,
                                                   double* out_result);

/*!
 * \brief Make prediction for a CSC sparse matrix using the native Apple Silicon Metal predictor.
 * \param handle Handle of booster
 * \param col_ptr Pointer to column headers
 * \param col_ptr_type Type of ``col_ptr``, can be ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to row indices (sorted ascending per column)
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param ncol_ptr Number of columns in the matrix + 1
 * \param nelem Number of nonzero elements in the matrix
 * \param num_row Number of rows
 * \param predict_type What should be predicted (``C_API_PREDICT_NORMAL``, ``_RAW_SCORE``, ``_LEAF_INDEX``, ``_CONTRIB``)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param parameter Additional parameters for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForCSCMetal(BoosterHandle handle,
                                                   const void* col_ptr,
                                                   int col_ptr_type,
                                                   const int32_t* indices,
                                                   const void* data,
                                                   int data_type,
                                                   int64_t ncol_ptr,
                                                   int64_t nelem,
                                                   int64_t num_row,
                                                   int predict_type,
                                                   int start_iteration,
                                                   int num_iteration,
                                                   const char* parameter,
                                                   int64_t* out_len,
                                                   double* out_result);

/*!
 * \brief Make zero-copy prediction directly from an Apple Metal ``id<MTLBuffer>`` input.
 *
 * Accepts a bridged ``id<MTLBuffer>`` (for example, the underlying Metal buffer of a PyTorch MPS
 * tensor or caller-allocated Metal buffer) and writes predictions either directly into a caller
 * ``id<MTLBuffer>`` (``out_mtl_buffer != NULL``) or into a host array (``out_host_result != NULL``).
 *
 * \param handle Handle of booster
 * \param in_mtl_buffer Bridged ``id<MTLBuffer>`` containing the dense feature matrix
 * \param in_byte_offset Byte offset into ``in_mtl_buffer``
 * \param data_type Input element type: ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows
 * \param ncol Number of features
 * \param is_row_major 1 for row-major, 0 for column-major
 * \param predict_type Prediction type (``C_API_PREDICT_NORMAL``, ``_RAW_SCORE``, ``_LEAF_INDEX``, ``_CONTRIB``)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param parameter Additional parameters for prediction
 * \param out_mtl_buffer Optional bridged ``id<MTLBuffer>`` receiving GPU output (mutually exclusive with ``out_host_result``)
 * \param out_byte_offset Byte offset into ``out_mtl_buffer`` (ignored when ``out_mtl_buffer == NULL``)
 * \param out_data_type Output element type: ``C_API_DTYPE_FLOAT64``, ``C_API_DTYPE_FLOAT32``,
 *                      or ``C_API_DTYPE_INT32`` (when ``predict_type == C_API_PREDICT_LEAF_INDEX``)
 * \param[out] out_len Number of output elements written
 * \param[out] out_host_result Optional host output buffer (used when ``out_mtl_buffer == NULL``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMTLBuffer(BoosterHandle handle,
                                                    void* in_mtl_buffer,
                                                    int64_t in_byte_offset,
                                                    int data_type,
                                                    int32_t nrow,
                                                    int32_t ncol,
                                                    int is_row_major,
                                                    int predict_type,
                                                    int start_iteration,
                                                    int num_iteration,
                                                    const char* parameter,
                                                    void* out_mtl_buffer,
                                                    int64_t out_byte_offset,
                                                    int out_data_type,
                                                    int64_t* out_len,
                                                    void* out_host_result);

/*!
 * \brief Choose CPU vs CUDA predictor for a host dense matrix using Falcata's canonical cost model.
 *
 * Implements the 3-stage lazy rule without touching CUDA when CPU wins:
 * - Stage 0: checks fixed buffer cap from shape + output width alone.
 * - Stage 1: computes mean splits/row on host and evaluates best-case GPU time.
 * - Stage 2: only if GPU could win, checks driver/device availability, free memory, and packed state.
 *
 * \param handle Handle of booster
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of columns (>= 0)
 * \param in_itemsize Input element size in bytes (4 for float32, 8 for float64)
 * \param predict_type Prediction type (C_API_PREDICT_NORMAL, _RAW_SCORE, _LEAF_INDEX, _CONTRIB)
 * \param start_iteration Start iteration
 * \param num_iteration Number of iterations (<= 0 means all)
 * \param parameter Optional prediction parameters (reads ``gpu_device_id`` and ``num_threads``)
 * \param num_threads Explicit CPU thread count (<= 0 uses ``parameter`` or OpenMP's ``omp_get_max_threads()`` capped by ``FLC_SetMaxThreads``)
 * \param gpu_loaded_override -1 to use process tracker, 0 to assume cold GPU kernels, 1 to assume warm
 * \param cost_overrides Optional array of 10 doubles overriding cost constants (NULL uses canonical defaults):
 *                       ``[cpu_s_per_split, cpu_s_per_value, gpu_load_s, gpu_pack_s_per_tree, gpu_call_s,
 *                       gpu_copy_bytes_per_s, gpu_splits_per_s, margin, max_buffer_bytes, max_free_fraction]``
 * \param[out] out_use_cuda Receives 1 if CUDA predictor is chosen, else 0
 * \param[out] out_diagnostics Optional array of 6 doubles receiving
 *                             ``[cpu_s, cuda_s, buffer_bytes, free_device_bytes, fits (0/1), probe_stage (0/1/2)]``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterChoosePredictDevice(BoosterHandle handle,
                                                    int64_t nrow,
                                                    int32_t ncol,
                                                    int in_itemsize,
                                                    int predict_type,
                                                    int start_iteration,
                                                    int num_iteration,
                                                    const char* parameter,
                                                    int num_threads,
                                                    int gpu_loaded_override,
                                                    const double* cost_overrides,
                                                    int* out_use_cuda,
                                                    double* out_diagnostics);

/*!
 * \brief Get the cost constants that the CPU-vs-CUDA prediction router uses on this host by default.
 *
 * One set for discrete GPUs and one for NVIDIA Tegra SoCs (Jetson), whose GPU shares the CPU's memory. Never
 * initializes CUDA.
 *
 * \param[out] out_costs Receives 10 doubles in the order of ``cost_overrides`` of ``FLC_BoosterChoosePredictDevice``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_GetAutoCudaCostDefaults(double* out_costs);

/*!
 * \brief Evaluate the native auto-CUDA prediction cost model directly from explicit inputs.
 *
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of columns (>= 0)
 * \param in_itemsize Input element size in bytes (e.g. 4 for float32, 8 for float64)
 * \param out_bytes_per_row Output buffer size per row in bytes
 * \param splits_per_row Expected split evaluations per row across the predicted trees
 * \param free_device_bytes Free CUDA device memory in bytes (< 0 when unavailable)
 * \param num_trees Total number of trees in the model (used when ``packed == 0``)
 * \param packed 1 if the model is already packed on device, else 0
 * \param loaded 1 if CUDA predictor kernels are already loaded, else 0
 * \param threads Effective CPU thread count (>= 1)
 * \param cost_overrides Optional 10-double override array matching ``FLC_BoosterChoosePredictDevice`` (NULL for defaults)
 * \param[out] out_use_cuda Receives 1 if CUDA is chosen, else 0
 * \param[out] out_diagnostics Optional 5-double array receiving ``[cpu_s, cuda_s, buffer_bytes, free_device_bytes, fits]``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EvaluateAutoCudaCost(int64_t nrow,
                                              int32_t ncol,
                                              int in_itemsize,
                                              int64_t out_bytes_per_row,
                                              double splits_per_row,
                                              double free_device_bytes,
                                              int32_t num_trees,
                                              int packed,
                                              int loaded,
                                              int threads,
                                              const double* cost_overrides,
                                              int* out_use_cuda,
                                              double* out_diagnostics);

/*!
 * \brief Predict a dense host matrix with native C-ABI device routing (auto, CPU, CUDA, or Metal) in one call.
 *
 * \param handle Handle of booster
 * \param data Pointer to dense 2-D float32 or float64 host matrix
 * \param data_type C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of columns (>= 0)
 * \param is_row_major 1 for C-contiguous, 0 for Fortran-contiguous
 * \param predict_type C_API_PREDICT_NORMAL, _RAW_SCORE, _LEAF_INDEX, or _CONTRIB
 * \param start_iteration Start iteration
 * \param num_iteration Number of iterations (<= 0 means all)
 * \param parameter Optional prediction parameter string
 * \param device_mode 0 = auto (cost-model routed: CUDA if chosen, else Metal if
 *                        ``FLC_BoosterChoosePredictDeviceMetal`` chooses it for row-major non-early-stop
 *                        inputs, else CPU),
 *                    1 = force CPU, 2 = force CUDA, 3 = force Metal (requires Metal device; falls back
 *                        to CPU for column-major, early-stopping, or unsupported model types inside
 *                        ``PredictMetal``)
 * \param deterministic Non-zero for bit-exact CPU parity on CUDA or Metal
 * \param cost_overrides Optional 10-double cost override array for CUDA routing (NULL uses canonical defaults)
 * \param[out] out_used_cuda Optional output receiving 1 if CUDA executed, else 0
 * \param[out] out_diagnostics Optional 6-double CUDA-router diagnostic array populated when ``device_mode == 0``
 *                             (filled with ``[NaN, NaN, NaN, NaN, NaN, -1]`` when ``device_mode != 0``)
 * \param[out] out_len Required non-null output receiving number of output elements written
 * \param[out] out_result Pre-allocated output buffer of ``double`` (required non-null when ``nrow > 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMatAuto(BoosterHandle handle,
                                                  const void* data,
                                                  int data_type,
                                                  int64_t nrow,
                                                  int32_t ncol,
                                                  int is_row_major,
                                                  int predict_type,
                                                  int start_iteration,
                                                  int num_iteration,
                                                  const char* parameter,
                                                  int device_mode,
                                                  int deterministic,
                                                  const double* cost_overrides,
                                                  int* out_used_cuda,
                                                  double* out_diagnostics,
                                                  int64_t* out_len,
                                                  double* out_result);

/*!
 * \brief Extended auto-routed dense matrix prediction reporting actual execution telemetry.
 *
 * ABI-compatible superset of ``FLC_BoosterPredictForMatAuto`` that additionally reports the
 * selected backend (``1`` = CPU, ``2`` = CUDA, ``3`` = Metal), the exact number of rows executed
 * on CPU, CUDA, and Metal (capturing internal fallbacks and mixed GPU/CPU page-alignment tails),
 * and a concise fallback reason string whenever any rows executed on CPU after a GPU backend was
 * selected.
 *
 * \param handle Handle of booster
 * \param data Pointer to dense input matrix (``float`` or ``double``)
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of columns (>= 0)
 * \param is_row_major Non-zero for row-major (C-contiguous), 0 for column-major (Fortran-contiguous)
 * \param predict_type ``C_API_PREDICT_NORMAL``, ``C_API_PREDICT_RAW_SCORE``,
 *                     ``C_API_PREDICT_LEAF_INDEX``, or ``C_API_PREDICT_CONTRIB``
 * \param start_iteration Start iteration index (>= 0)
 * \param num_iteration Number of iterations (<= 0 means all)
 * \param parameter Optional prediction parameter string
 * \param device_mode 0 = auto, 1 = force CPU, 2 = force CUDA, 3 = force Metal
 * \param deterministic Non-zero for bit-exact CPU parity on CUDA or Metal
 * \param cost_overrides Optional 10-double cost override array for CUDA routing (NULL uses canonical defaults)
 * \param[out] out_selected_backend Optional output receiving 1 (CPU), 2 (CUDA), or 3 (Metal)
 * \param[out] out_cpu_rows Optional output receiving number of rows actually executed on CPU
 * \param[out] out_cuda_rows Optional output receiving number of rows actually executed on CUDA
 * \param[out] out_metal_rows Optional output receiving number of rows actually executed on Metal
 * \param fallback_reason_buf_len Byte capacity of ``out_fallback_reason`` (may be 0)
 * \param[out] out_fallback_reason_len Optional output receiving required byte length of the fallback reason
 *                                     string (including NUL terminator when non-empty; 1 for empty string)
 * \param[out] out_fallback_reason Optional char buffer receiving NUL-terminated fallback reason string
 *                                 (empty string ``""`` when no fallback occurred)
 * \param[out] out_diagnostics Optional 6-double CUDA-router diagnostic array (same semantics as
 *                             ``FLC_BoosterPredictForMatAuto``)
 * \param[out] out_len Required non-null output receiving number of output elements written
 * \param[out] out_result Pre-allocated output buffer of ``double`` (required non-null when ``nrow > 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMatAutoEx(BoosterHandle handle,
                                                    const void* data,
                                                    int data_type,
                                                    int64_t nrow,
                                                    int32_t ncol,
                                                    int is_row_major,
                                                    int predict_type,
                                                    int start_iteration,
                                                    int num_iteration,
                                                    const char* parameter,
                                                    int device_mode,
                                                    int deterministic,
                                                    const double* cost_overrides,
                                                    int* out_selected_backend,
                                                    int64_t* out_cpu_rows,
                                                    int64_t* out_cuda_rows,
                                                    int64_t* out_metal_rows,
                                                    size_t fallback_reason_buf_len,
                                                    int64_t* out_fallback_reason_len,
                                                    char* out_fallback_reason,
                                                    double* out_diagnostics,
                                                    int64_t* out_len,
                                                    double* out_result);

/*!
 * \brief Make prediction for a new dataset.
 * \note
 * You should pre-allocate memory for ``out_result``:
 *   - for normal and raw score, its length is equal to ``num_class * num_data``;
 *   - for leaf index, its length is equal to ``num_class * num_data * num_iteration``;
 *   - for feature contributions, its length is equal to ``num_class * num_data * (num_feature + 1)``.
 * \param handle Handle of booster
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param is_row_major 1 for row-major, 0 for column-major
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iteration for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMat(BoosterHandle handle,
                                                const void* data,
                                                int data_type,
                                                int32_t nrow,
                                                int32_t ncol,
                                                int is_row_major,
                                                int predict_type,
                                                int start_iteration,
                                                int num_iteration,
                                                const char* parameter,
                                                int64_t* out_len,
                                                double* out_result);

/*!
 * \brief Single-pass virtual ensemble prediction for a dense matrix (CPU or CUDA).
 *
 * Evaluates ``virtual_ensembles_count`` truncated prefix models (each summing trees
 * ``0 .. e_m - 1``) at evenly spaced endpoints ``e_0 < e_1 < ... < e_{K-1} == end_iter``
 * while walking every tree in the forest once. When ``start_iteration <= 0``, the first
 * endpoint defaults to ``max(1, end_iter / 2)`` (skipping early burn-in); when
 * ``start_iteration > 0``, it specifies the first endpoint (clamped down if fewer than
 * ``virtual_ensembles_count`` distinct iterations remain). Unlike ``FLC_BoosterPredictForMat``,
 * ``num_iteration > 0`` specifies the absolute final endpoint ``end_iter`` (``<= 0`` uses all
 * iterations in the model).
 *
 * Call ``FLC_BoosterVirtualEnsembleOutputWidth`` first to determine ``out_width`` and
 * pre-allocate ``out_result`` with at least ``nrow * out_width`` doubles.
 * Output layout per row:
 *   - ``C_API_VIRTUAL_ENSEMBLE_MEMBERS`` (0): ``K * C`` doubles (``[member][output]``).
 *   - ``C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY`` (1):
 *       * ``rmse_with_uncertainty`` (non-raw): 3 doubles ``[mean, knowledge_var, data_var]``
 *       * binary classification (non-raw): 3 doubles ``[mean_prob, knowledge_mi, data_entropy]``
 *       * multiclass classification (non-raw): 3 doubles ``[total_entropy, knowledge_mi, data_entropy]``
 *       * scalar regression/ranking/survival (or raw C=1): 2 doubles ``[mean, knowledge_var]``
 *       * multi-output regression / raw C>1: ``2 * C`` doubles ``[mean_0, var_0, ..., mean_{C-1}, var_{C-1}]``
 *
 * \param handle Handle of booster
 * \param data Pointer to dense host matrix
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64`` (CUDA); CPU also accepts small integer/float16 types
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param is_row_major 1 for row-major (C-contiguous), 0 for column-major (F-contiguous)
 * \param virtual_ensembles_count Number of virtual ensemble prefix models (>= 2)
 * \param predict_type ``C_API_VIRTUAL_ENSEMBLE_MEMBERS`` (0) or ``C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY`` (1)
 * \param start_iteration First virtual endpoint (<= 0 for automatic ``max(1, end_iter / 2)``)
 * \param num_iteration Effective total iterations ``end_iter`` (<= 0 for all iterations)
 * \param raw_score Non-zero to skip objective output transform (not supported with ``TOTAL_UNCERTAINTY`` on ``average_output`` forests)
 * \param use_cuda Non-zero to run on GPU via ``CUDAPredictor``
 * \param deterministic Non-zero for tree-order summation on CUDA (ignored on CPU)
 * \param parameter Optional prediction parameter string (e.g. ``num_threads``, ``gpu_device_id``)
 * \param out_capacity Capacity of ``out_result`` in doubles (``<= 0`` skips capacity check; ``> 0`` fails if ``< nrow * out_width``)
 * \param[out] out_len Number of doubles written (``nrow * out_width``)
 * \param[out] out_width Number of doubles per row (optional, may be nullptr)
 * \param[out] out_result Caller-allocated output buffer of length at least ``nrow * out_width``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictVirtualEnsembleForMat(BoosterHandle handle,
                                                              const void* data,
                                                              int data_type,
                                                              int32_t nrow,
                                                              int32_t ncol,
                                                              int is_row_major,
                                                              int virtual_ensembles_count,
                                                              int predict_type,
                                                              int start_iteration,
                                                              int num_iteration,
                                                              int raw_score,
                                                              int use_cuda,
                                                              int deterministic,
                                                              const char* parameter,
                                                              int64_t out_capacity,
                                                              int64_t* out_len,
                                                              int32_t* out_width,
                                                              double* out_result);

/*!
 * \brief Extended variant of ``FLC_BoosterPredictVirtualEnsembleForMat`` with explicit device selection.
 * \param handle Handle of booster
 * \param data Pointer to dense host matrix
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64`` (CUDA/Metal); CPU also accepts small integer/float16 types
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param is_row_major 1 for row-major (C-contiguous), 0 for column-major (F-contiguous)
 * \param virtual_ensembles_count Number of virtual ensemble prefix models (>= 2)
 * \param predict_type ``C_API_VIRTUAL_ENSEMBLE_MEMBERS`` (0) or ``C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY`` (1)
 * \param start_iteration First virtual endpoint (<= 0 for automatic ``max(1, end_iter / 2)``)
 * \param num_iteration Effective total iterations ``end_iter`` (<= 0 for all iterations)
 * \param raw_score Non-zero to skip objective output transform
 * \param device_mode 0 = CPU, 1 = CUDA via ``CUDAPredictor``, 2 = Apple Metal via ``MetalPredictor``
 * \param deterministic Non-zero for tree-order summation on GPU (ignored on CPU)
 * \param parameter Optional prediction parameter string (e.g. ``num_threads``, ``gpu_device_id``)
 * \param out_capacity Capacity of ``out_result`` in doubles (``<= 0`` skips capacity check; ``> 0`` fails if ``< nrow * out_width``)
 * \param[out] out_len Number of doubles written (``nrow * out_width``)
 * \param[out] out_width Number of doubles per row (optional, may be nullptr)
 * \param[out] out_result Caller-allocated output buffer of length at least ``nrow * out_width``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictVirtualEnsembleForMatEx(BoosterHandle handle,
                                                                const void* data,
                                                                int data_type,
                                                                int32_t nrow,
                                                                int32_t ncol,
                                                                int is_row_major,
                                                                int virtual_ensembles_count,
                                                                int predict_type,
                                                                int start_iteration,
                                                                int num_iteration,
                                                                int raw_score,
                                                                int device_mode,
                                                                int deterministic,
                                                                const char* parameter,
                                                                int64_t out_capacity,
                                                                int64_t* out_len,
                                                                int32_t* out_width,
                                                                double* out_result);

/*!
 * \brief Query output width per row for ``FLC_BoosterPredictVirtualEnsembleForMat``.
 * \param handle Handle of booster
 * \param virtual_ensembles_count Number of virtual ensemble prefix models (>= 2)
 * \param predict_type ``C_API_VIRTUAL_ENSEMBLE_MEMBERS`` (0) or ``C_API_VIRTUAL_ENSEMBLE_TOTAL_UNCERTAINTY`` (1)
 * \param start_iteration First virtual endpoint (<= 0 for automatic ``max(1, end_iter / 2)``)
 * \param num_iteration Effective total iterations ``end_iter`` (<= 0 for all iterations)
 * \param raw_score Non-zero to skip objective output transform
 * \param[out] out_width Number of output doubles per row (must be non-null)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterVirtualEnsembleOutputWidth(BoosterHandle handle,
                                                            int virtual_ensembles_count,
                                                            int predict_type,
                                                            int start_iteration,
                                                            int num_iteration,
                                                            int raw_score,
                                                            int32_t* out_width);

/*!
 * \brief Predict PGBM-style propagated mean and variance for a dense host matrix.
 *
 * Propagates per-leaf delta-method variances recorded during training with
 * ``pgbm_leaf_variance=true`` through the boosting ensemble:
 * ``var_t = max(0, var_{t-1} + v_t - 2 * tree_correlation * sqrt(var_{t-1} * v_t))``.
 * Output layout per row is 2 doubles: ``[mean, variance]``.
 *
 * \param handle Handle of booster
 * \param data Pointer to dense host matrix
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64`` (CUDA); CPU also accepts small integer/float16 types
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param is_row_major 1 for row-major (C-contiguous), 0 for column-major (F-contiguous)
 * \param start_iteration First iteration (0-based)
 * \param num_iteration Number of iterations (<= 0 for all remaining iterations)
 * \param tree_correlation Optional pointer to cross-tree correlation in ``[-1.0, 0.5]`` (nullptr uses model default)
 * \param init_var Optional pointer to initial variance override ``>= 0.0`` (nullptr uses model baseline variance, default 0.0)
 * \param raw_score Non-zero to skip objective output transform and return raw-space ``(mean, variance)``
 * \param use_cuda Non-zero to run on GPU via ``CUDAPredictor``
 * \param parameter Optional prediction parameter string (e.g. ``num_threads``, ``gpu_device_id``)
 * \param out_capacity Capacity of ``out_result`` in doubles (``<= 0`` skips capacity check; ``> 0`` fails if ``< nrow * 2``)
 * \param[out] out_len Number of doubles written (``nrow * 2``)
 * \param[out] out_result Caller-allocated output buffer of length at least ``nrow * 2``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictPGBMForMat(BoosterHandle handle,
                                                  const void* data,
                                                  int data_type,
                                                  int32_t nrow,
                                                  int32_t ncol,
                                                  int is_row_major,
                                                  int start_iteration,
                                                  int num_iteration,
                                                  const double* tree_correlation,
                                                  const double* init_var,
                                                  int raw_score,
                                                  int use_cuda,
                                                  const char* parameter,
                                                  int64_t out_capacity,
                                                  int64_t* out_len,
                                                  double* out_result);

/*!
 * \brief Extended variant of ``FLC_BoosterPredictPGBMForMat`` with explicit device selection.
 * \param handle Handle of booster
 * \param data Pointer to dense host matrix
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64`` (CUDA/Metal); CPU also accepts small integer/float16 types
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param is_row_major 1 for row-major (C-contiguous), 0 for column-major (F-contiguous)
 * \param start_iteration First iteration (0-based)
 * \param num_iteration Number of iterations (<= 0 for all remaining iterations)
 * \param tree_correlation Optional pointer to cross-tree correlation in ``[-1.0, 0.5]`` (nullptr uses model default)
 * \param init_var Optional pointer to initial variance override ``>= 0.0`` (nullptr uses model baseline variance, default 0.0)
 * \param raw_score Non-zero to skip objective output transform and return raw-space ``(mean, variance)``
 * \param device_mode 0 = CPU, 1 = CUDA via ``CUDAPredictor``, 2 = Apple Metal via ``MetalPredictor``
 * \param parameter Optional prediction parameter string (e.g. ``num_threads``, ``gpu_device_id``)
 * \param out_capacity Capacity of ``out_result`` in doubles (``<= 0`` skips capacity check; ``> 0`` fails if ``< nrow * 2``)
 * \param[out] out_len Number of doubles written (``nrow * 2``)
 * \param[out] out_result Caller-allocated output buffer of length at least ``nrow * 2``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictPGBMForMatEx(BoosterHandle handle,
                                                    const void* data,
                                                    int data_type,
                                                    int32_t nrow,
                                                    int32_t ncol,
                                                    int is_row_major,
                                                    int start_iteration,
                                                    int num_iteration,
                                                    const double* tree_correlation,
                                                    const double* init_var,
                                                    int raw_score,
                                                    int device_mode,
                                                    const char* parameter,
                                                    int64_t out_capacity,
                                                    int64_t* out_len,
                                                    double* out_result);

/*!
 * \brief Compute 1D, 2D, or k-D partial dependence for a fitted booster on CPU or CUDA.
 *
 * Supports both Friedman (2001) exact weighted-tree traversal (``C_API_PDP_METHOD_RECURSION``,
 * no background data needed, raw margin output) and zero-copy empirical averaging over a
 * background matrix (``C_API_PDP_METHOD_BRUTE``, raw margin or converted response output).
 *
 * \param handle Handle of booster
 * \param target_features Array of ``num_target_features`` distinct 0-based feature indices (1 <= count <= 8)
 * \param num_target_features Number of target features (e.g. 1 for 1D PDP, 2 for 2D PDP)
 * \param grid_values Row-major ``[num_grid_points][num_target_features]`` grid coordinates
 * \param num_grid_points Number of grid points to evaluate
 * \param data Optional background dense host matrix (required when ``method == C_API_PDP_METHOD_BRUTE``, ignored for recursion)
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64`` (ignored when ``data == nullptr``)
 * \param nrow Number of rows in ``data`` (must be > 0 for brute method)
 * \param ncol Number of columns in ``data``
 * \param is_row_major 1 for row-major (C-contiguous), 0 for column-major (F-contiguous)
 * \param sample_weight Optional pointer to ``nrow`` non-negative finite sample weights (brute method only; nullptr for uniform)
 * \param method ``C_API_PDP_METHOD_RECURSION`` (0) or ``C_API_PDP_METHOD_BRUTE`` (1)
 * \param raw_score Non-zero for raw margin output (required for recursion), 0 for transformed response output
 * \param start_iteration First iteration (0-based)
 * \param num_iteration Number of iterations (<= 0 for all remaining iterations)
 * \param use_cuda 2 to run on Apple Metal, 1 to run on CUDA via ``CUDAPredictor``, 0 for CPU, -1 for automatic selection
 * \param parameter Optional prediction parameter string (e.g. ``num_threads``, ``gpu_device_id``)
 * \param out_capacity Capacity of ``out_result`` in doubles (must be >= ``num_grid_points * num_output``)
 * \param[out] out_len Number of doubles written to ``out_result`` (``num_grid_points * num_output``)
 * \param[out] out_result Row-major ``[num_grid_points][num_output]`` partial dependence values
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPartialDependence(BoosterHandle handle,
                                                  const int32_t* target_features,
                                                  int32_t num_target_features,
                                                  const double* grid_values,
                                                  int32_t num_grid_points,
                                                  const void* data,
                                                  int data_type,
                                                  int32_t nrow,
                                                  int32_t ncol,
                                                  int is_row_major,
                                                  const double* sample_weight,
                                                  int method,
                                                  int raw_score,
                                                  int start_iteration,
                                                  int num_iteration,
                                                  int use_cuda,
                                                  const char* parameter,
                                                  int64_t out_capacity,
                                                  int64_t* out_len,
                                                  double* out_result);

/*!
 * \brief Calibrate PGBM ``tree_correlation`` in ``[-1.0, 0.5]`` by minimizing Gaussian NLL on validation data.
 *
 * Performs a coarse grid bracket followed by golden-section refinement over ``[-1.0, 0.5]``.
 *
 * \param handle Handle of booster trained with ``pgbm_leaf_variance=true``
 * \param data Pointer to dense host validation matrix
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64`` (CUDA); CPU also accepts small integer/float16 types
 * \param nrow Number of validation rows (must be > 0)
 * \param ncol Number of columns
 * \param is_row_major 1 for row-major (C-contiguous), 0 for column-major (F-contiguous)
 * \param label Pointer to ``nrow`` finite target labels
 * \param weight Optional pointer to ``nrow`` non-negative finite sample weights (may be nullptr)
 * \param start_iteration First iteration (0-based)
 * \param num_iteration Number of iterations (<= 0 for all remaining iterations)
 * \param init_var Optional pointer to initial variance override ``>= 0.0`` (nullptr uses model baseline variance, default 0.0)
 * \param raw_score Non-zero to calibrate against raw-space ``(mean, variance)``
 * \param use_cuda Non-zero to collect leaves / score on GPU via ``CUDAPredictor``
 * \param update_booster Non-zero to persist the calibrated correlation on the booster without altering other config parameters
 * \param parameter Optional prediction parameter string (e.g. ``num_threads``, ``gpu_device_id``)
 * \param[out] out_tree_correlation Optimal calibrated ``tree_correlation`` in ``[-1.0, 0.5]`` (must be non-null)
 * \param[out] out_best_nll Achieved validation Gaussian NLL at the calibrated correlation (optional, may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCalibratePGBM(BoosterHandle handle,
                                              const void* data,
                                              int data_type,
                                              int32_t nrow,
                                              int32_t ncol,
                                              int is_row_major,
                                              const double* label,
                                              const double* weight,
                                              int start_iteration,
                                              int num_iteration,
                                              const double* init_var,
                                              int raw_score,
                                              int use_cuda,
                                              int update_booster,
                                              const char* parameter,
                                              double* out_tree_correlation,
                                              double* out_best_nll);

/*!
 * \brief Extended variant of ``FLC_BoosterCalibratePGBM`` with explicit device selection.
 * \param handle Handle of booster trained with ``pgbm_leaf_variance=true``
 * \param data Pointer to dense host validation matrix
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64`` (CUDA/Metal); CPU also accepts small integer/float16 types
 * \param nrow Number of validation rows (must be > 0)
 * \param ncol Number of columns
 * \param is_row_major 1 for row-major (C-contiguous), 0 for column-major (F-contiguous)
 * \param label Pointer to ``nrow`` finite target labels
 * \param weight Optional pointer to ``nrow`` non-negative finite sample weights (may be nullptr)
 * \param start_iteration First iteration (0-based)
 * \param num_iteration Number of iterations (<= 0 for all remaining iterations)
 * \param init_var Optional pointer to initial variance override ``>= 0.0`` (nullptr uses model baseline variance, default 0.0)
 * \param raw_score Non-zero to calibrate against raw-space ``(mean, variance)``
 * \param device_mode 0 = CPU, 1 = CUDA via ``CUDAPredictor``, 2 = Apple Metal via ``MetalPredictor``
 * \param update_booster Non-zero to persist the calibrated correlation on the booster without altering other config parameters
 * \param parameter Optional prediction parameter string (e.g. ``num_threads``, ``gpu_device_id``)
 * \param[out] out_tree_correlation Optimal calibrated ``tree_correlation`` in ``[-1.0, 0.5]`` (must be non-null)
 * \param[out] out_best_nll Achieved validation Gaussian NLL at the calibrated correlation (optional, may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCalibratePGBMEx(BoosterHandle handle,
                                                const void* data,
                                                int data_type,
                                                int32_t nrow,
                                                int32_t ncol,
                                                int is_row_major,
                                                const double* label,
                                                const double* weight,
                                                int start_iteration,
                                                int num_iteration,
                                                const double* init_var,
                                                int raw_score,
                                                int device_mode,
                                                int update_booster,
                                                const char* parameter,
                                                double* out_tree_correlation,
                                                double* out_best_nll);

/*!
 * \brief Compute exact symmetric ``(1 - alpha)`` predictive quantile intervals from predicted
 *        natural parameters of a distributional Booster (``objective=distributional``).
 *        Supports ``normal``, ``laplace``, ``lognormal``, and ``student_t`` families natively in C++
 *        using the Booster's authoritative stored objective metadata.
 * \param handle Handle of booster (must have a distributional objective)
 * \param params Row-major natural parameter array of shape ``(nrow, ncol)`` returned by normal prediction
 * \param nrow Number of rows (``>= 0``)
 * \param ncol Number of parameter columns (must match family width: 2 for normal/laplace/lognormal, 3 for student_t)
 * \param alpha Miscoverage level strictly in ``(0, 1)`` (e.g. 0.1 for 90% central intervals)
 * \param family_override Optional distribution family name; if non-empty, must match the Booster's native family
 * \param[out] out_point Caller-allocated buffer of length ``nrow`` receiving point estimates (median for lognormal)
 * \param[out] out_lower Caller-allocated buffer of length ``nrow`` receiving lower ``alpha / 2`` quantiles
 * \param[out] out_upper Caller-allocated buffer of length ``nrow`` receiving upper ``1 - alpha / 2`` quantiles
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterDistributionalIntervals(BoosterHandle handle,
                                                        const double* params,
                                                        int64_t nrow,
                                                        int32_t ncol,
                                                        double alpha,
                                                        const char* family_override,
                                                        double* out_point,
                                                        double* out_lower,
                                                        double* out_upper);

/*!
 * \brief Expected value of each row of an ``objective=ordinal_cdf`` Booster's normal predictions.
 *        ``out_result[i] = center + sum_k coefficients[k] * probabilities[i, k]``, with the values of
 *        ``FLC_BoosterGetOrdinalInfo``.
 * \param handle Handle of booster (must have the ordinal_cdf objective)
 * \param probabilities Row-major tail probabilities of shape ``(nrow, ncol)`` returned by normal prediction
 * \param nrow Number of rows (``>= 0``)
 * \param ncol Number of columns (must match the number of thresholds)
 * \param data_on_device 1 when ``probabilities`` and ``out_result`` are CUDA device pointers, 0 for host memory
 * \param stream ``cudaStream_t`` the device input was produced on (the computation runs on it); nullptr for the
 *        legacy default stream. Ignored for host inputs
 * \param[out] out_result Caller-allocated buffer of length ``nrow``, in the same memory as ``probabilities``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterOrdinalExpectedValue(BoosterHandle handle,
                                                     const double* probabilities,
                                                     int64_t nrow,
                                                     int32_t ncol,
                                                     int data_on_device,
                                                     void* stream,
                                                     double* out_result);

/*!
 * \brief Predict the expected value ``E[y | x]`` of an ``objective=ordinal_cdf`` Booster on a dense matrix using
 *        the native CUDA predictor. With ``deterministic=0`` each row chunk is converted and reduced on the device
 *        before copying back one double per row; with ``deterministic=1`` raw chunk scores are converted on the host
 *        using host libm ``exp`` and reduced per chunk for bit-identity with CPU prediction.
 * \param handle Handle of booster (must have the ordinal_cdf objective)
 * \param data Pointer to dense feature matrix (host or CUDA device pointer)
 * \param data_type Type of ``data`` elements: ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows (``>= 0``)
 * \param ncol Number of columns (``>= 0``)
 * \param row_stride Stride between consecutive rows in elements
 * \param col_stride Stride between consecutive columns in elements
 * \param data_on_device 1 when ``data`` and ``out_result`` are CUDA device pointers, 0 for host memory
 * \param stream ``cudaStream_t`` for device inputs (nullptr for the legacy default stream); ignored for host inputs
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, ``<= 0`` means no limit
 * \param parameter Other parameters for prediction
 * \param deterministic 1 for in-order tree summation (CPU bit-identity), 0 for default pairwise order
 * \param[out] out_len Number of output elements written (equals ``nrow``)
 * \param[out] out_result Caller-allocated buffer of ``nrow`` doubles in the same memory as ``data``
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictOrdinalMeanForMatCUDA(BoosterHandle handle,
                                                             const void* data,
                                                             int data_type,
                                                             int64_t nrow,
                                                             int32_t ncol,
                                                             int64_t row_stride,
                                                             int64_t col_stride,
                                                             int data_on_device,
                                                             void* stream,
                                                             int start_iteration,
                                                             int num_iteration,
                                                             const char* parameter,
                                                             int deterministic,
                                                             int64_t* out_len,
                                                             double* out_result,
                                                             int64_t* out_stats);

/*!
 * \brief Predict the expected value ``E[y | x]`` of an ``objective=ordinal_cdf`` Booster on a CSR sparse matrix
 *        using the native CUDA predictor. With ``deterministic=0`` each row chunk is reduced on the device before
 *        copying back one double per row; with ``deterministic=1`` raw chunk scores are converted on the host for
 *        CPU bit-identity.
 * \param handle Handle of booster (must have the ordinal_cdf objective)
 * \param indptr Pointer to row headers (length ``nindptr``)
 * \param indptr_type Type of ``indptr``: ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to column indices (length ``nelem``)
 * \param data Pointer to nonzero values (length ``nelem``)
 * \param data_type Type of ``data``: ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nindptr Number of entries in ``indptr`` (``nrow + 1``)
 * \param nelem Number of nonzero elements
 * \param num_col Number of columns
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, ``<= 0`` means no limit
 * \param parameter Other parameters for prediction
 * \param deterministic 1 for in-order tree summation (CPU bit-identity), 0 for default pairwise order
 * \param[out] out_len Number of output elements written (equals ``nrow``)
 * \param[out] out_result Caller-allocated host buffer of ``nrow`` doubles
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictOrdinalMeanForCSRCUDA(BoosterHandle handle,
                                                             const void* indptr,
                                                             int indptr_type,
                                                             const int32_t* indices,
                                                             const void* data,
                                                             int data_type,
                                                             int64_t nindptr,
                                                             int64_t nelem,
                                                             int64_t num_col,
                                                             int start_iteration,
                                                             int num_iteration,
                                                             const char* parameter,
                                                             int deterministic,
                                                             int64_t* out_len,
                                                             double* out_result,
                                                             int64_t* out_stats);

/*!
 * \brief Predict the expected value ``E[y | x]`` of an ``objective=ordinal_cdf`` Booster on a CSC sparse matrix
 *        using the native CUDA predictor. With ``deterministic=0`` each row chunk is reduced on the device before
 *        copying back one double per row; with ``deterministic=1`` raw chunk scores are converted on the host for
 *        CPU bit-identity.
 * \param handle Handle of booster (must have the ordinal_cdf objective)
 * \param col_ptr Pointer to column headers (length ``ncol_ptr``)
 * \param col_ptr_type Type of ``col_ptr``: ``C_API_DTYPE_INT32`` or ``C_API_DTYPE_INT64``
 * \param indices Pointer to row indices sorted ascending per column (length ``nelem``)
 * \param data Pointer to nonzero values (length ``nelem``)
 * \param data_type Type of ``data``: ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param ncol_ptr Number of entries in ``col_ptr`` (``ncol + 1``)
 * \param nelem Number of nonzero elements
 * \param num_row Number of rows
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, ``<= 0`` means no limit
 * \param parameter Other parameters for prediction
 * \param deterministic 1 for in-order tree summation (CPU bit-identity), 0 for default pairwise order
 * \param[out] out_len Number of output elements written (equals ``num_row``)
 * \param[out] out_result Caller-allocated host buffer of ``num_row`` doubles
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictOrdinalMeanForCSCCUDA(BoosterHandle handle,
                                                             const void* col_ptr,
                                                             int col_ptr_type,
                                                             const int32_t* indices,
                                                             const void* data,
                                                             int data_type,
                                                             int64_t ncol_ptr,
                                                             int64_t nelem,
                                                             int64_t num_row,
                                                             int start_iteration,
                                                             int num_iteration,
                                                             const char* parameter,
                                                             int deterministic,
                                                             int64_t* out_len,
                                                             double* out_result,
                                                             int64_t* out_stats);

/*!
 * \brief Thresholds and expected-value weights of an ``objective=ordinal_cdf`` Booster.
 *        Call it with ``capacity`` 0 to get the number of thresholds first.
 * \param handle Handle of booster
 * \param capacity Length of ``out_thresholds`` and ``out_coefficients``; they are filled only if it is large enough
 * \param[out] out_num_thresholds Number of thresholds, 0 for any other objective
 * \param[out] out_thresholds Ascending label thresholds. Output ``k`` is ``P(y >= t)`` for ``t > 0`` and
 *        ``P(y <= t)`` for ``t <= 0`` (may be nullptr)
 * \param[out] out_coefficients Signed interval width of each threshold (may be nullptr)
 * \param[out] out_center Expected value when every tail probability is 0 (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetOrdinalInfo(BoosterHandle handle,
                                               int32_t capacity,
                                               int32_t* out_num_thresholds,
                                               double* out_thresholds,
                                               double* out_coefficients,
                                               double* out_center);

/*!
 * \brief Compute symmetric Gaussian ``(1 - alpha)`` predictive intervals from PGBM mean and variance.
 *
 * Uses the native high-accuracy normal inverse survival function (``DistNormalInvSF``) in C++
 * to compute ``lower[i] = mean[i] - z * sqrt(max(variance[i], 0))`` and
 * ``upper[i] = mean[i] + z * sqrt(max(variance[i], 0))`` with ``z = Phi^{-1}(1 - alpha / 2)``.
 * Negative variances are clamped to ``0.0`` while ``NaN`` variances propagate as ``NaN`` intervals.
 *
 * \param mean Length-``nrow`` array of predicted PGBM means
 * \param variance Length-``nrow`` array of predicted PGBM variances (negative values clamped to 0; NaN propagates)
 * \param nrow Number of rows (>= 0)
 * \param alpha Miscoverage level strictly in ``(0, 1)`` with ``0.5 * alpha > 0`` (e.g. 0.1 for 90% central intervals)
 * \param[out] out_lower Caller-allocated buffer of length ``nrow`` receiving lower bounds
 * \param[out] out_upper Caller-allocated buffer of length ``nrow`` receiving upper bounds
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPGBMIntervals(const double* mean,
                                              const double* variance,
                                              int64_t nrow,
                                              double alpha,
                                              double* out_lower,
                                              double* out_upper);

/*!
 * \brief Make prediction for a new dataset. This method re-uses the internal predictor structure
 *        from previous calls and is optimized for single row invocation.
 * \note
 * You should pre-allocate memory for ``out_result``:
 *   - for normal and raw score, its length is equal to ``num_class * num_data``;
 *   - for leaf index, its length is equal to ``num_class * num_data * num_iteration``;
 *   - for feature contributions, its length is equal to ``num_class * num_data * (num_feature + 1)``.
 * \param handle Handle of booster
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param ncol Number columns
 * \param is_row_major 1 for row-major, 0 for column-major
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iteration for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMatSingleRow(BoosterHandle handle,
                                                         const void* data,
                                                         int data_type,
                                                         int ncol,
                                                         int is_row_major,
                                                         int predict_type,
                                                         int start_iteration,
                                                         int num_iteration,
                                                         const char* parameter,
                                                         int64_t* out_len,
                                                         double* out_result);

/*!
 * \brief Initialize and return a ``FastConfigHandle`` for use with ``FLC_BoosterPredictForMatSingleRowFast``.
 *
 * Release the ``FastConfig`` by passing its handle to ``FLC_FastConfigFree`` when no longer needed.
 *
 * \param handle Booster handle
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param ncol Number of columns
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_fastConfig FastConfig object with which you can call ``FLC_BoosterPredictForMatSingleRowFast``
 * \return 0 when it succeeds, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMatSingleRowFastInit(BoosterHandle handle,
                                                                 const int predict_type,
                                                                 const int start_iteration,
                                                                 const int num_iteration,
                                                                 const int data_type,
                                                                 const int32_t ncol,
                                                                 const char* parameter,
                                                                 FastConfigHandle *out_fastConfig);

/*!
 * \brief Faster variant of ``FLC_BoosterPredictForMatSingleRow``.
 *
 * Score a single row after setup with ``FLC_BoosterPredictForMatSingleRowFastInit``.
 *
 * By removing the setup steps from this call extra optimizations can be made like
 * initializing the config only once, instead of once per call.
 *
 * \note
 *   Setting up the number of threads is only done once at ``FLC_BoosterPredictForMatSingleRowFastInit``
 *   instead of at each prediction.
 *   If you use a different number of threads in other calls, you need to start the setup process over,
 *   or that number of threads will be used for these calls as well.
 *
 * \param fastConfig_handle FastConfig object handle returned by ``FLC_BoosterPredictForMatSingleRowFastInit``
 * \param data Single-row array data (no other way than row-major form).
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when it succeeds, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMatSingleRowFast(FastConfigHandle fastConfig_handle,
                                                             const void* data,
                                                             int64_t* out_len,
                                                             double* out_result);

/*!
 * \brief Initialize and return a ``FastConfigHandle`` for use with ``FLC_BoosterPredictForMatFast``.
 *
 * Pre-parses prediction parameters and pre-initializes the internal predictor so repeated single-row
 * or multi-row dense matrix predictions avoid per-call config parsing and predictor construction.
 * Release the ``FastConfig`` by passing its handle to ``FLC_FastConfigFree`` when no longer needed.
 *
 * \param handle Booster handle
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32``, ``C_API_DTYPE_FLOAT64``, ``C_API_DTYPE_INT8``, ``C_API_DTYPE_INT16``, ``C_API_DTYPE_UINT8``, ``C_API_DTYPE_UINT16`` or ``C_API_DTYPE_FLOAT16``
 * \param ncol Number of columns
 * \param is_row_major 1 for row-major, 0 for column-major
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_num_pred_one_row Optional (may be nullptr) number of predicted values per row
 * \param[out] out_fastConfig FastConfig object with which you can call ``FLC_BoosterPredictForMatFast``
 * \return 0 when it succeeds, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMatFastInit(BoosterHandle handle,
                                                      const int predict_type,
                                                      const int start_iteration,
                                                      const int num_iteration,
                                                      const int data_type,
                                                      const int32_t ncol,
                                                      const int is_row_major,
                                                      const char* parameter,
                                                      int64_t* out_num_pred_one_row,
                                                      FastConfigHandle* out_fastConfig);

/*!
 * \brief Faster variant of ``FLC_BoosterPredictForMat`` supporting any ``nrow >= 0`` (single-row and batch).
 *
 * Reuses the pre-parsed configuration and pre-initialized predictor inside ``fastConfig_handle``
 * created with ``FLC_BoosterPredictForMatFastInit``. Thread-safe for concurrent predictions on the
 * same ``FastConfigHandle``; automatically refreshes if the booster is mutated, or fails if the
 * per-row output width changed.
 *
 * \note
 *   Concurrent calls on a shared handle with large batches each launch an OpenMP team; pass
 *   ``num_threads=1`` in ``parameter`` when driving parallelism from caller threads.
 *
 * \param fastConfig_handle FastConfig object handle returned by ``FLC_BoosterPredictForMatFastInit``
 * \param data Pointer to the dense matrix data (may be nullptr when ``nrow == 0``)
 * \param nrow Number of rows (>= 0)
 * \param[out] out_len Optional (may be nullptr) length of output result
 * \param[out] out_result Pointer to pre-allocated array with predictions (may be nullptr when ``nrow == 0``)
 * \return 0 when it succeeds, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMatFast(FastConfigHandle fastConfig_handle,
                                                  const void* data,
                                                  const int32_t nrow,
                                                  int64_t* out_len,
                                                  double* out_result);

/*!
 * \brief Make prediction for a new dataset presented in a form of array of pointers to rows.
 * \note
 * You should pre-allocate memory for ``out_result``:
 *   - for normal and raw score, its length is equal to ``num_class * num_data``;
 *   - for leaf index, its length is equal to ``num_class * num_data * num_iteration``;
 *   - for feature contributions, its length is equal to ``num_class * num_data * (num_feature + 1)``.
 * \param handle Handle of booster
 * \param data Pointer to the data space
 * \param data_type Type of ``data`` pointer, can be ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows
 * \param ncol Number columns
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iteration for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForMats(BoosterHandle handle,
                                                 const void** data,
                                                 int data_type,
                                                 int32_t nrow,
                                                 int32_t ncol,
                                                 int predict_type,
                                                 int start_iteration,
                                                 int num_iteration,
                                                 const char* parameter,
                                                 int64_t* out_len,
                                                 double* out_result);

/*!
 * \brief Make prediction for a new dataset.
 * \deprecated This function is deprecated in favor of ``FLC_BoosterPredictForArrowStream``.
 * \note
 * You should pre-allocate memory for ``out_result``:
 *   - for normal and raw score, its length is equal to ``num_class * num_data``;
 *   - for leaf index, its length is equal to ``num_class * num_data * num_iteration``;
 *   - for feature contributions, its length is equal to ``num_class * num_data * (num_feature + 1)``.
 * \param handle Handle of booster
 * \param n_chunks The number of Arrow arrays passed to this function
 * \param chunks Pointer to the list of Arrow arrays
 * \param schema Pointer to the schema of all Arrow arrays
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iteration for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT FALCATA_DEPRECATED("Use FLC_BoosterPredictForArrowStream instead.")
int FLC_BoosterPredictForArrow(BoosterHandle handle,
                                                  int64_t n_chunks,
                                                  struct ArrowArray* chunks,
                                                  struct ArrowSchema* schema,
                                                  int predict_type,
                                                  int start_iteration,
                                                  int num_iteration,
                                                  const char* parameter,
                                                  int64_t* out_len,
                                                  double* out_result);

/*!
 * \brief Make prediction for a new dataset.
 * \note
 * You should pre-allocate memory for ``out_result``:
 *   - for normal and raw score, its length is equal to ``num_class * num_data``;
 *   - for leaf index, its length is equal to ``num_class * num_data * num_iteration``;
 *   - for feature contributions, its length is equal to ``num_class * num_data * (num_feature + 1)``.
 * \param handle Handle of booster
 * \param stream Arrow stream pointer
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iteration for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForArrowStream(BoosterHandle handle,
                                                        struct ArrowArrayStream* stream,
                                                        int predict_type,
                                                        int start_iteration,
                                                        int num_iteration,
                                                        const char* parameter,
                                                        int64_t* out_len,
                                                        double* out_result);

/*!
 * \brief Make prediction for an Arrow C Stream using the native Apple Silicon Metal predictor.
 * \param handle Handle of booster
 * \param stream Pointer to ArrowArrayStream (consumed and released)
 * \param predict_type What should be predicted (``C_API_PREDICT_NORMAL``, ``_RAW_SCORE``, ``_LEAF_INDEX``, ``_CONTRIB``)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForArrowStreamMetal(BoosterHandle handle,
                                                             struct ArrowArrayStream* stream,
                                                             int predict_type,
                                                             int start_iteration,
                                                             int num_iteration,
                                                             const char* parameter,
                                                             int64_t* out_len,
                                                             double* out_result);

/*!
 * \brief Make predictions for an Arrow C Stream (e.g. PyArrow Table / RecordBatch / Polars DataFrame)
 *        using the native CUDA predictor.
 * \note
 * Uploads Arrow columns directly to a column-major GPU buffer (zero-copy H2D for float32/float64 without nulls,
 * and GPU-native unpacking + validity-bitmap-to-NaN conversion for all supported integer, boolean, and nullable
 * Arrow types) and runs native CUDA prediction.
 * Pre-allocate ``out_result`` in host memory:
 *   - for normal and raw score, ``num_class * nrow`` doubles, row-major;
 *   - for leaf index, ``num_class * nrow * num_iteration`` ``int32_t`` values, row-major;
 *   - for feature contributions, ``num_class * nrow * (num_feature + 1)`` doubles, row-major;
 *   - for SHAP interactions, ``num_class * nrow * (num_feature + 1) * (num_feature + 1)`` doubles, row-major.
 * \param handle Handle of booster
 * \param stream Arrow stream pointer
 * \param predict_type What should be predicted (``C_API_PREDICT_NORMAL``, ``_RAW_SCORE``, ``_LEAF_INDEX``,
 *        ``_CONTRIB``, or ``_INTERACTIONS``)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, <= 0 means no limit
 * \param parameter Other parameters for prediction
 * \param deterministic 1 for in-order tree summation (CPU bit-identity), 0 for default pairwise order
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to pre-allocated host output buffer
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForArrowStreamCUDA(BoosterHandle handle,
                                                            struct ArrowArrayStream* stream,
                                                            int predict_type,
                                                            int start_iteration,
                                                            int num_iteration,
                                                            const char* parameter,
                                                            int deterministic,
                                                            int64_t* out_len,
                                                            void* out_result,
                                                            int64_t* out_stats);

/*!
 * \brief Predict the expected value ``E[y | x]`` of an ``objective=ordinal_cdf`` Booster on an Arrow C Stream
 *        using the native CUDA predictor. With ``deterministic=0`` each chunk is reduced on the device before copying
 *        back one double per row; with ``deterministic=1`` raw chunk scores are converted on the host for CPU
 *        bit-identity.
 * \param handle Handle of booster (must have the ordinal_cdf objective)
 * \param stream Arrow stream pointer
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, ``<= 0`` means no limit
 * \param parameter Other parameters for prediction
 * \param deterministic 1 for in-order tree summation (CPU bit-identity), 0 for default pairwise order
 * \param[out] out_len Number of output elements written (equals total rows in ``stream``)
 * \param[out] out_result Caller-allocated host buffer of ``nrow`` doubles
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictOrdinalMeanForArrowStreamCUDA(BoosterHandle handle,
                                                                     struct ArrowArrayStream* stream,
                                                                     int start_iteration,
                                                                     int num_iteration,
                                                                     const char* parameter,
                                                                     int deterministic,
                                                                     int64_t* out_len,
                                                                     double* out_result,
                                                                     int64_t* out_stats);

/*!
 * \brief Predict exact TreeSHAP feature contributions for an Arrow C Data Stream and fold them onto the input
 *        columns on the GPU before copying the result to host memory, matching ``FLC_BoosterContribToInput``.
 * \note
 * To query the required output length before allocating ``out_result``, call ``FLC_BoosterContribToInput`` with
 * ``contrib = NULL``, ``contrib_len = 0``, ``out_capacity = 0``, ``out = NULL``, and the same row count,
 * ``start_iteration``, ``num_iteration``, ``column_sources``, and ``num_source_columns``.
 * \param handle Handle of booster
 * \param stream Arrow stream pointer
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations to predict, <= 0 means no limit
 * \param parameter Other parameters for prediction
 * \param deterministic 1 for deterministic mode, 0 for default
 * \param column_sources Optional (NULL: none) ``2 * expected_input_cols`` array mapping each model input column to
 *        two source columns in ``[0, num_source_columns)``, as in ``FLC_BoosterContribToInput``
 * \param num_source_columns Number of columns ``column_sources`` refers to (ignored when ``column_sources == NULL``)
 * \param[out] out_len Number of doubles written: ``nrow * num_outputs * (out_cols + 1)``
 * \param[out] out_result Pointer to pre-allocated host buffer of ``*out_len`` doubles
 * \param[out] out_stats Optional 4-element stats array (forest bytes, scratch bytes, chunks, chunk rows)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictContribToInputForArrowStreamCUDA(BoosterHandle handle,
                                                                        struct ArrowArrayStream* stream,
                                                                        int start_iteration,
                                                                        int num_iteration,
                                                                        const char* parameter,
                                                                        int deterministic,
                                                                        const int32_t* column_sources,
                                                                        int32_t num_source_columns,
                                                                        int64_t* out_len,
                                                                        double* out_result,
                                                                        int64_t* out_stats);

/*!
 * \brief Make prediction directly from per-column typed host buffers (e.g. mixed-dtype / categorical pandas DataFrames).
 * \note
 * You should pre-allocate memory for ``out_result``:
 *   - for normal and raw score, its length is equal to ``num_class * nrow``;
 *   - for leaf index, its length is equal to ``num_class * nrow * num_iteration``;
 *   - for feature contributions, its length is equal to ``num_class * nrow * (num_feature + 1)``.
 * \param handle Handle of booster
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param col_data Array of ``ncol`` pointers to each column's element buffer
 * \param col_na_mask Optional array of ``ncol`` pointers to contiguous 1-byte NA masks (nonzero = missing/NaN);
 *                    the outer array or any individual entry may be nullptr
 * \param col_dtypes Array of ``ncol`` ``C_API_DTYPE_*`` codes (all numeric, float16 and bool types supported)
 * \param col_strides Optional array of ``ncol`` signed byte strides between consecutive rows; nullptr means contiguous
 * \param col_flags Optional array of ``ncol`` ``C_API_COLUMN_FLAG_*`` bitmasks; nullptr means all zero
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iteration for prediction, <= 0 means no limit
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_len Length of output result
 * \param[out] out_result Pointer to array with predictions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForColumnArrays(BoosterHandle handle,
                                                       int32_t nrow,
                                                       int32_t ncol,
                                                       const void* const* col_data,
                                                       const uint8_t* const* col_na_mask,
                                                       const int* col_dtypes,
                                                       const int64_t* col_strides,
                                                       const int* col_flags,
                                                       int predict_type,
                                                       int start_iteration,
                                                       int num_iteration,
                                                       const char* parameter,
                                                       int64_t* out_len,
                                                       double* out_result);

/*!
 * \brief Initialize and return a ``FastConfigHandle`` for use with ``FLC_BoosterPredictForColumnArraysFast``.
 *
 * Pre-parses prediction parameters and pre-initializes the internal predictor so repeated columnar
 * predictions (e.g. mixed-dtype / categorical pandas DataFrames) avoid per-call config parsing and
 * predictor construction.
 * Release the ``FastConfig`` by passing its handle to ``FLC_FastConfigFree`` when no longer needed.
 *
 * \param handle Booster handle
 * \param predict_type What should be predicted
 *   - ``C_API_PREDICT_NORMAL``: normal prediction, with transform (if needed);
 *   - ``C_API_PREDICT_RAW_SCORE``: raw score;
 *   - ``C_API_PREDICT_LEAF_INDEX``: leaf index;
 *   - ``C_API_PREDICT_CONTRIB``: feature contributions (SHAP values)
 * \param start_iteration Start index of the iteration to predict
 * \param num_iteration Number of iterations for prediction, <= 0 means no limit
 * \param ncol Number of columns (>= 0)
 * \param parameter Other parameters for prediction, e.g. early stopping for prediction
 * \param[out] out_num_pred_one_row Optional (may be nullptr) number of predicted values per row
 * \param[out] out_fastConfig FastConfig object with which you can call ``FLC_BoosterPredictForColumnArraysFast``
 * \return 0 when it succeeds, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForColumnArraysFastInit(BoosterHandle handle,
                                                               const int predict_type,
                                                               const int start_iteration,
                                                               const int num_iteration,
                                                               const int32_t ncol,
                                                               const char* parameter,
                                                               int64_t* out_num_pred_one_row,
                                                               FastConfigHandle* out_fastConfig);

/*!
 * \brief Faster variant of ``FLC_BoosterPredictForColumnArrays`` supporting any ``nrow >= 0``.
 *
 * Reuses the pre-parsed configuration and pre-initialized predictor inside ``fastConfig_handle``
 * created with ``FLC_BoosterPredictForColumnArraysFastInit``. Thread-safe for concurrent predictions
 * on the same ``FastConfigHandle``; automatically refreshes if the booster is mutated, or fails if
 * the per-row output width changed.
 *
 * \param fastConfig_handle FastConfig object handle returned by ``FLC_BoosterPredictForColumnArraysFastInit``
 * \param nrow Number of rows (>= 0)
 * \param col_data Array of ``ncol`` pointers to each column's element buffer
 * \param col_na_mask Optional array of ``ncol`` pointers to contiguous 1-byte NA masks (nonzero = missing/NaN);
 *                    the outer array or any individual entry may be nullptr
 * \param col_dtypes Array of ``ncol`` ``C_API_DTYPE_*`` codes (all numeric, float16 and bool types supported)
 * \param col_strides Optional array of ``ncol`` signed byte strides between consecutive rows; nullptr means contiguous
 * \param col_flags Optional array of ``ncol`` ``C_API_COLUMN_FLAG_*`` bitmasks; nullptr means all zero
 * \param[out] out_len Optional (may be nullptr) length of output result
 * \param[out] out_result Pointer to pre-allocated array with predictions (may be nullptr when ``nrow == 0``)
 * \return 0 when it succeeds, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterPredictForColumnArraysFast(FastConfigHandle fastConfig_handle,
                                                           const int32_t nrow,
                                                           const void* const* col_data,
                                                           const uint8_t* const* col_na_mask,
                                                           const int* col_dtypes,
                                                           const int64_t* col_strides,
                                                           const int* col_flags,
                                                           int64_t* out_len,
                                                           double* out_result);

/*!
 * \brief Save model into file.
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be saved
 * \param num_iteration Index of the iteration that should be saved, <= 0 means save all
 * \param feature_importance_type Type of feature importance, can be ``C_API_FEATURE_IMPORTANCE_SPLIT`` or ``C_API_FEATURE_IMPORTANCE_GAIN``
 * \param filename The name of the file
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterSaveModel(BoosterHandle handle,
                                            int start_iteration,
                                            int num_iteration,
                                            int feature_importance_type,
                                            const char* filename);

/*!
 * \brief Save model to string.
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be saved
 * \param num_iteration Index of the iteration that should be saved, <= 0 means save all
 * \param feature_importance_type Type of feature importance, can be ``C_API_FEATURE_IMPORTANCE_SPLIT`` or ``C_API_FEATURE_IMPORTANCE_GAIN``
 * \param buffer_len String buffer length, if ``buffer_len < out_len``, you should re-allocate buffer
 * \param[out] out_len Actual output length
 * \param[out] out_str String of model, should pre-allocate memory
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterSaveModelToString(BoosterHandle handle,
                                                    int start_iteration,
                                                    int num_iteration,
                                                    int feature_importance_type,
                                                    int64_t buffer_len,
                                                    int64_t* out_len,
                                                    char* out_str);

/*!
 * \brief Save model to string into a newly allocated buffer.
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be saved
 * \param num_iteration Index of the iteration that should be saved, <= 0 means save all
 * \param feature_importance_type Type of feature importance, can be ``C_API_FEATURE_IMPORTANCE_SPLIT`` or ``C_API_FEATURE_IMPORTANCE_GAIN``
 * \param[out] out_len Exact output length in bytes (excluding the trailing NUL terminator)
 * \param[out] out_str Newly allocated NUL-terminated UTF-8 string; release with ``FLC_FreeOwnedBuffer``
 * \return 0 when succeed, -1 when failure happens
 *
 * This entry point serializes the model once without requiring the caller to guess the output buffer size.
 * Unlike ``FLC_BoosterSaveModelToString``, ``*out_len`` excludes the trailing NUL terminator
 * (the buffer is still NUL-terminated at ``(*out_str)[*out_len]``).
 * On failure, ``*out_len`` is reset to 0 and ``*out_str`` is reset to NULL.
 */
FALCATA_C_EXPORT int FLC_BoosterSaveModelToStringOwned(BoosterHandle handle,
                                                       int start_iteration,
                                                       int num_iteration,
                                                       int feature_importance_type,
                                                       int64_t* out_len,
                                                       char** out_str);

/*!
 * \brief Save model in the FALB binary format.
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be saved
 * \param num_iteration Index of the iteration that should be saved, <= 0 means save all
 * \param feature_importance_type Type of feature importance, can be ``C_API_FEATURE_IMPORTANCE_SPLIT`` or ``C_API_FEATURE_IMPORTANCE_GAIN``
 * \param with_stats Non-zero to include structural stats (leaf/internal counts and weights)
 * \param with_diagnostics Non-zero to include split_gain / internal_value
 * \param f32_leaves Non-zero to store leaf values as f32 (LOSSY, ~6e-8 relative; f64 default keeps predictions bit-identical)
 * \param compress_level zlib level 0-9; 0 leaves sections raw and mmap-able
 * \param buffer_len Buffer length; if ``buffer_len < out_len`` you should re-allocate and call again
 * \param[out] out_len Actual output length in bytes (binary, NOT NUL-terminated)
 * \param[out] out_buf Model bytes, should pre-allocate memory
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterSaveModelToBinary(BoosterHandle handle,
                                                  int start_iteration,
                                                  int num_iteration,
                                                  int feature_importance_type,
                                                  int with_stats,
                                                  int with_diagnostics,
                                                  int f32_leaves,
                                                  int compress_level,
                                                  int64_t buffer_len,
                                                  int64_t* out_len,
                                                  char* out_buf);

/*! \brief Save a binary model into a newly allocated buffer.
 * \param handle Booster handle
 * \param start_iteration First iteration to save
 * \param num_iteration Number of iterations to save; <= 0 means all
 * \param feature_importance_type Split or gain importance enum
 * \param with_stats Include structural counts and weights when nonzero
 * \param with_diagnostics Include split_gain / internal_value when nonzero
 * \param f32_leaves Store leaf values as float32 when nonzero
 * \param compress_level Compression level from 0 through 9
 * \param[out] out_len Exact output length in bytes
 * \param[out] out_buf Newly allocated output; release with FLC_FreeOwnedBuffer
 * \return 0 on success, -1 on failure
 *
 * This entry point serializes the model once for bindings that cannot predict
 * the output size in advance. On failure, outputs are reset to zero and null.
 */
FALCATA_C_EXPORT int FLC_BoosterSaveModelToBinaryOwned(BoosterHandle handle,
                                                       int start_iteration,
                                                       int num_iteration,
                                                       int feature_importance_type,
                                                       int with_stats,
                                                       int with_diagnostics,
                                                       int f32_leaves,
                                                       int compress_level,
                                                       int64_t* out_len,
                                                       char** out_buf);

/*! \brief Release a buffer returned by an owned-buffer API. */
FALCATA_C_EXPORT void FLC_FreeOwnedBuffer(char* buffer);

/*!
 * \brief Export a booster to Treelite v4/v5 JSON (matching ``dump_as_json``) in a library-owned UTF-8 buffer.
 *
 * When ``expand_pools`` is non-zero, splits on 1-way ``CatCTRPool`` features,
 * 1-way ``FeaturePool`` frequency features (when missing/key-0 routes identically to unseen),
 * and 1-term affine ``ObliquePool`` projections are rewritten into native Treelite splits on
 * raw features. Multi-column pools and sparse oblique tree splits include complete
 * ``falcata_preprocessing`` tables. Vector-leaf models are exported using Treelite
 * ``leaf_vector_shape`` and array-valued ``leaf_value`` nodes.
 * Free ``*out_buf`` with ``FLC_FreeOwnedBuffer``.
 *
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be exported
 * \param num_iteration Number of iterations to export (``<= 0`` exports all iterations)
 * \param expand_pools Non-zero to eliminate eligible 1-way embedded pools into raw feature splits
 * \param raw_score Non-zero to emit ``identity`` postprocessor and un-averaged raw margins
 * \param[out] out_len Actual output length in bytes (excluding any NUL terminator)
 * \param[out] out_buf Newly allocated UTF-8 JSON buffer (free with ``FLC_FreeOwnedBuffer``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterExportTreeliteJsonOwned(BoosterHandle handle,
                                                        int start_iteration,
                                                        int num_iteration,
                                                        int expand_pools,
                                                        int raw_score,
                                                        int64_t* out_len,
                                                        char** out_buf);

/*!
 * \brief Export a booster to a standalone ONNX protobuf binary (``.onnx``, IR v8, opset 18 + ``ai.onnx.ml`` v3).
 *
 * Compiles embedded ``CatCTRPool`` (1-way/2-way), ``FeaturePool`` (interactions, group-by,
 * frequency), ``ObliquePool`` (v1 affine + NA summary blocks), sparse oblique tree splits,
 * scalar or vector-leaf trees (``TreeEnsembleRegressor``), and output transforms into a single
 * self-contained ONNX graph operating on raw ``float32[N, P_raw]`` inputs.
 * Free ``*out_buf`` with ``FLC_FreeOwnedBuffer``.
 *
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be exported
 * \param num_iteration Number of iterations to export (``<= 0`` exports all iterations)
 * \param model_name Optional graph/model name (NULL or empty defaults to ``"falcata_model"``)
 * \param raw_score Non-zero to skip objective post-transform and emit raw margins
 * \param[out] out_len Actual output length in bytes (raw binary protobuf)
 * \param[out] out_buf Newly allocated binary protobuf buffer (free with ``FLC_FreeOwnedBuffer``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterExportOnnxOwned(BoosterHandle handle,
                                                int start_iteration,
                                                int num_iteration,
                                                const char* model_name,
                                                int raw_score,
                                                int64_t* out_len,
                                                char** out_buf);

/*!
 * \brief Export a booster to PMML 4.4 XML in a library-owned UTF-8 buffer.
 *
 * Emits ``<DataDictionary>``, ``<TransformationDictionary>`` (for embedded pools and
 * sparse oblique hyperplanes), and ``<MiningModel>`` tree segmentation.
 * Free ``*out_buf`` with ``FLC_FreeOwnedBuffer``.
 *
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be exported
 * \param num_iteration Number of iterations to export (``<= 0`` exports all iterations)
 * \param model_name Optional model name (NULL or empty defaults to ``"falcata_model"``)
 * \param raw_score Non-zero to omit output link transformation
 * \param[out] out_len Actual output length in bytes (excluding any NUL terminator)
 * \param[out] out_buf Newly allocated UTF-8 XML buffer (free with ``FLC_FreeOwnedBuffer``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterExportPmmlOwned(BoosterHandle handle,
                                                int start_iteration,
                                                int num_iteration,
                                                const char* model_name,
                                                int raw_score,
                                                int64_t* out_len,
                                                char** out_buf);

/*!
 * \brief Export a booster as a text model for stock LightGBM (4.x) in a library-owned buffer.
 *
 * Succeeds only when LightGBM predicts the model as Falcata does. Fails, with the reason in ``FLC_GetLastError``,
 * for sparse oblique splits, vector or linear leaves, embedded CatCTR / Feature / Oblique pools, composite models, and
 * objectives LightGBM does not have or whose output it converts differently (``class_share`` forests).
 * Parameters LightGBM does not know are left out, and ``device_type`` is written as ``cpu``.
 * The buffer is NUL-terminated. Free ``*out_buf`` with ``FLC_FreeOwnedBuffer``.
 *
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be exported
 * \param num_iteration Number of iterations to export (``<= 0`` exports all iterations)
 * \param feature_importance_type Type of feature importance to write (``C_API_FEATURE_IMPORTANCE_SPLIT`` or ``_GAIN``)
 * \param[out] out_len Length of the text in bytes, without the NUL terminator
 * \param[out] out_buf Newly allocated text model (free with ``FLC_FreeOwnedBuffer``)
 * \param[out] out_warnings Newly allocated text, one line for each thing other than the predictions that LightGBM gets
 *                          wrong for this model, such as NaN feature contributions; empty if there is none (free with
 *                          ``FLC_FreeOwnedBuffer``). NULL logs them as warnings instead, which ``verbosity=-1`` hides
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterExportLightGBMOwned(BoosterHandle handle,
                                                    int start_iteration,
                                                    int num_iteration,
                                                    int feature_importance_type,
                                                    int64_t* out_len,
                                                    char** out_buf,
                                                    char** out_warnings);

/*!
 * \brief Turn the feature contributions of a prediction into contributions of the columns the caller passes in, on the
 *        scale the model's output transform is applied to.
 *
 * ``C_API_PREDICT_CONTRIB`` returns one value per feature the trees split on, adding up to the raw score. This
 * function changes two things:
 *  - a model with embedded pools (CatCTR, FeaturePool, oblique projections) also splits on features computed from the
 *    input columns. Each computed feature's contribution is divided over the columns it is computed from: an oblique
 *    projection by absolute weight, an SVD component by absolute loading, everything else equally;
 *  - the values are divided by the number of iterations in the range for a random forest, whose output is the average
 *    of its trees, and by the temperature of a calibrated composite.
 * Every row's values still add up to one number per output: the margin that the output transform is applied to.
 * ``contrib`` and ``out`` are in host memory, and the function runs on the CPU for every device type.
 *
 * \param handle Handle of booster
 * \param contrib Contributions, ``nrow`` x outputs x (model features + 1), as the dense prediction functions return
 *                them; the last value of each output is the expected value
 * \param contrib_len Number of values in ``contrib``
 * \param nrow Number of rows
 * \param start_iteration Start index of the iteration ``contrib`` was predicted with
 * \param num_iteration Number of iterations ``contrib`` was predicted with (``<= 0`` means no limit)
 * \param column_sources Optional (NULL: none): when the caller computed the model's input columns itself, the two columns
 *                       of its own that input column c comes from, at ``2 * c`` and ``2 * c + 1``. Each gets half of the
 *                       column's contribution; pass the same one twice for a single source. The result is then over
 *                       those columns
 * \param num_source_columns Number of columns ``column_sources`` refers to
 * \param out_capacity Number of values ``out`` has room for; fails when the result has more
 * \param[out] out_len Number of values of the result, ``nrow`` x outputs x (columns + 1)
 * \param[out] out Pre-allocated result, which must not overlap ``contrib``; NULL to only get ``out_len``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterContribToInput(BoosterHandle handle,
                                               const double* contrib,
                                               int64_t contrib_len,
                                               int64_t nrow,
                                               int start_iteration,
                                               int num_iteration,
                                               const int32_t* column_sources,
                                               int32_t num_source_columns,
                                               int64_t out_capacity,
                                               int64_t* out_len,
                                               double* out);

/*! \brief Release a double buffer returned by an owned-buffer API. */
FALCATA_C_EXPORT void FLC_FreeOwnedDoubleBuffer(double* buffer);

/*!
 * \brief Load an existing booster from a FALB binary model.
 * \param buf Model bytes
 * \param len Length of ``buf`` in bytes
 * \param[out] out_num_iterations Number of iterations of this booster
 * \param[out] out Handle of created booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreateFromBinary(const char* buf,
                                                 int64_t len,
                                                 int* out_num_iterations,
                                                 BoosterHandle* out);

/*!
 * \brief Import an XGBoost JSON model buffer directly into a Falcata booster.
 * \param json_str UTF-8 JSON buffer (need not be NUL-terminated)
 * \param json_len Length of ``json_str`` in bytes
 * \param feature_names Optional feature name override array (ignored when ``num_feature_names < 0``)
 * \param num_feature_names Number of entries in ``feature_names``, or ``< 0`` to use names from the JSON
 * \param[out] out_num_iterations Number of iterations of this booster
 * \param[out] out Handle of created booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreateFromXGBoostJson(const char* json_str,
                                                      int64_t json_len,
                                                      const char** feature_names,
                                                      int num_feature_names,
                                                      int* out_num_iterations,
                                                      BoosterHandle* out);

/*!
 * \brief Import an XGBoost JSON model file directly into a Falcata booster.
 * \param filename Path to the XGBoost ``.json`` model file
 * \param feature_names Optional feature name override array (ignored when ``num_feature_names < 0``)
 * \param num_feature_names Number of entries in ``feature_names``, or ``< 0`` to use names from the JSON
 * \param[out] out_num_iterations Number of iterations of this booster
 * \param[out] out Handle of created booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreateFromXGBoostFile(const char* filename,
                                                      const char** feature_names,
                                                      int num_feature_names,
                                                      int* out_num_iterations,
                                                      BoosterHandle* out);

/*!
 * \brief Import a CatBoost JSON model buffer directly into a Falcata booster.
 * \param json_str UTF-8 JSON buffer (need not be NUL-terminated)
 * \param json_len Length of ``json_str`` in bytes
 * \param feature_names Optional feature name override array (ignored when ``num_feature_names < 0``)
 * \param num_feature_names Number of entries in ``feature_names``, or ``< 0`` to use names from the JSON
 * \param[out] out_num_iterations Number of iterations of this booster
 * \param[out] out Handle of created booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreateFromCatBoostJson(const char* json_str,
                                                       int64_t json_len,
                                                       const char** feature_names,
                                                       int num_feature_names,
                                                       int* out_num_iterations,
                                                       BoosterHandle* out);

/*!
 * \brief Import a CatBoost JSON model file directly into a Falcata booster.
 * \param filename Path to the CatBoost ``.json`` model file
 * \param feature_names Optional feature name override array (ignored when ``num_feature_names < 0``)
 * \param num_feature_names Number of entries in ``feature_names``, or ``< 0`` to use names from the JSON
 * \param[out] out_num_iterations Number of iterations of this booster
 * \param[out] out Handle of created booster
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreateFromCatBoostFile(const char* filename,
                                                       const char** feature_names,
                                                       int num_feature_names,
                                                       int* out_num_iterations,
                                                       BoosterHandle* out);

/*!
 * \brief Dump model to JSON.
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be dumped
 * \param num_iteration Index of the iteration that should be dumped, <= 0 means dump all
 * \param feature_importance_type Type of feature importance, can be ``C_API_FEATURE_IMPORTANCE_SPLIT`` or ``C_API_FEATURE_IMPORTANCE_GAIN``
 * \param buffer_len String buffer length, if ``buffer_len < out_len``, you should re-allocate buffer
 * \param[out] out_len Actual output length
 * \param[out] out_str JSON format string of model, should pre-allocate memory
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterDumpModel(BoosterHandle handle,
                                            int start_iteration,
                                            int num_iteration,
                                            int feature_importance_type,
                                            int64_t buffer_len,
                                            int64_t* out_len,
                                            char* out_str);

/*!
 * \brief Dump model to JSON into a newly allocated buffer.
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be dumped
 * \param num_iteration Index of the iteration that should be dumped, <= 0 means dump all
 * \param feature_importance_type Type of feature importance, can be ``C_API_FEATURE_IMPORTANCE_SPLIT`` or ``C_API_FEATURE_IMPORTANCE_GAIN``
 * \param[out] out_len Exact output length in bytes (excluding the trailing NUL terminator)
 * \param[out] out_str Newly allocated NUL-terminated UTF-8 JSON string; release with ``FLC_FreeOwnedBuffer``
 * \return 0 when succeed, -1 when failure happens
 *
 * This entry point serializes the model once without requiring the caller to guess the output buffer size.
 * Unlike ``FLC_BoosterDumpModel``, ``*out_len`` excludes the trailing NUL terminator
 * (the buffer is still NUL-terminated at ``(*out_str)[*out_len]``).
 * On failure, ``*out_len`` is reset to 0 and ``*out_str`` is reset to NULL.
 */
FALCATA_C_EXPORT int FLC_BoosterDumpModelOwned(BoosterHandle handle,
                                               int start_iteration,
                                               int num_iteration,
                                               int feature_importance_type,
                                               int64_t* out_len,
                                               char** out_str);

/*!
 * \brief Dump a single tree and minimal model metadata to JSON into a newly allocated buffer.
 * \param handle Handle of booster
 * \param tree_index Zero-based index of the tree to dump
 * \param[out] out_len Exact output length in bytes (excluding the trailing NUL terminator)
 * \param[out] out_str Newly allocated NUL-terminated UTF-8 JSON string; release with ``FLC_FreeOwnedBuffer``
 * \return 0 when succeed, -1 when failure happens (e.g., ``tree_index`` out of range)
 *
 * The returned JSON contains model header fields (``name``, ``version``, ``num_class``,
 * ``num_tree_per_iteration``, ``label_index``, ``max_feature_idx``, ``objective`` when present,
 * ``average_output``, ``feature_names``, ``monotone_constraints``) and a single-element
 * ``tree_info`` array for ``tree_index``. Unlike ``FLC_BoosterDumpModel``, ``*out_len`` excludes
 * the trailing NUL terminator (the buffer is still NUL-terminated at ``(*out_str)[*out_len]``).
 * On failure, ``*out_len`` is reset to 0 and ``*out_str`` is reset to NULL.
 */
FALCATA_C_EXPORT int FLC_BoosterDumpSingleTreeOwned(BoosterHandle handle,
                                                    int tree_index,
                                                    int64_t* out_len,
                                                    char** out_str);

/*!
 * \brief Query required buffer sizes for exporting booster trees into columnar dataframe arrays.
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be exported
 * \param num_iteration Number of iterations that should be exported, <= 0 means export all
 * \param[out] out_num_nodes Total number of tree nodes (rows in the dataframe)
 * \param[out] out_node_index_buf_len Total byte length required for ``out_node_index_buf``
 * \param[out] out_cat_threshold_buf_len Total byte length required for ``out_cat_threshold_buf`` (0 if no categorical splits)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetTreesToDataFrameSizes(BoosterHandle handle,
                                                         int start_iteration,
                                                         int num_iteration,
                                                         int64_t* out_num_nodes,
                                                         int64_t* out_node_index_buf_len,
                                                         int64_t* out_cat_threshold_buf_len);

/*!
 * \brief Export booster trees directly into pre-allocated columnar arrays matching ``Booster.trees_to_dataframe()``.
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration that should be exported
 * \param num_iteration Number of iterations that should be exported, <= 0 means export all
 * \param num_nodes Length (in rows) of the node arrays, must equal ``out_num_nodes`` from ``FLC_BoosterGetTreesToDataFrameSizes``
 * \param node_index_buf_len Length (in bytes) of ``out_node_index_buf``, must equal ``out_node_index_buf_len`` from ``FLC_BoosterGetTreesToDataFrameSizes``
 * \param cat_threshold_buf_len Length (in bytes) of ``out_cat_threshold_buf``, must equal ``out_cat_threshold_buf_len`` from ``FLC_BoosterGetTreesToDataFrameSizes`` (0 when no categorical bytes are needed)
 * \param[out] out_tree_index Array of length ``num_nodes`` receiving 0-based tree indices
 * \param[out] out_node_depth Array of length ``num_nodes`` receiving 1-based node depths
 * \param[out] out_node_index_offsets Array of length ``num_nodes + 1`` receiving byte offsets into ``out_node_index_buf``
 * \param[out] out_node_index_buf Buffer of length ``node_index_buf_len`` receiving concatenated ASCII node index strings (e.g., ``"0-S0"``, ``"0-L1"``)
 * \param[out] out_left_child_row Array of length ``num_nodes`` receiving row indices of left children, or -1 for leaves
 * \param[out] out_right_child_row Array of length ``num_nodes`` receiving row indices of right children, or -1 for leaves
 * \param[out] out_parent_row Array of length ``num_nodes`` receiving row indices of parents, or -1 for roots
 * \param[out] out_split_feature Array of length ``num_nodes`` receiving 0-based split feature indices, or -1 for leaves
 * \param[out] out_split_gain Array of length ``num_nodes`` receiving split gains, or NaN for leaves
 * \param[out] out_threshold Array of length ``num_nodes`` receiving numerical split thresholds, or NaN for leaves and categorical splits
 * \param[out] out_cat_threshold_offsets Optional array of length ``num_nodes + 1`` receiving byte offsets into ``out_cat_threshold_buf`` (may be NULL if ``cat_threshold_buf_len == 0``)
 * \param[out] out_cat_threshold_buf Optional buffer of length ``cat_threshold_buf_len`` receiving concatenated ``"||"``-joined categorical thresholds (may be NULL if ``cat_threshold_buf_len == 0``)
 * \param[out] out_decision_type Array of length ``num_nodes`` receiving codes: 0=leaf/null, 1=``"<="``, 2=``"=="``
 * \param[out] out_missing_direction Array of length ``num_nodes`` receiving codes: 0=leaf/null, 1=``"right"``, 2=``"left"``
 * \param[out] out_missing_type Array of length ``num_nodes`` receiving codes: 0=leaf/null, 1=``"None"``, 2=``"Zero"``, 3=``"NaN"``
 * \param[out] out_value Array of length ``num_nodes`` receiving internal or leaf values
 * \param[out] out_weight Array of length ``num_nodes`` receiving internal or leaf weights, or NaN for single-node trees
 * \param[out] out_count Array of length ``num_nodes`` receiving internal or leaf counts, or -1 for single-node trees
 * \param[out] out_flags Optional pointer receiving a bitmask of ``C_API_TREES_DF_FLAG_*`` summary flags (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterTreesToDataFrame(BoosterHandle handle,
                                                 int start_iteration,
                                                 int num_iteration,
                                                 int64_t num_nodes,
                                                 int64_t node_index_buf_len,
                                                 int64_t cat_threshold_buf_len,
                                                 int64_t* out_tree_index,
                                                 int64_t* out_node_depth,
                                                 int64_t* out_node_index_offsets,
                                                 char* out_node_index_buf,
                                                 int32_t* out_left_child_row,
                                                 int32_t* out_right_child_row,
                                                 int32_t* out_parent_row,
                                                 int32_t* out_split_feature,
                                                 double* out_split_gain,
                                                 double* out_threshold,
                                                 int64_t* out_cat_threshold_offsets,
                                                 char* out_cat_threshold_buf,
                                                 int8_t* out_decision_type,
                                                 int8_t* out_missing_direction,
                                                 int8_t* out_missing_type,
                                                 double* out_value,
                                                 double* out_weight,
                                                 int64_t* out_count,
                                                 uint32_t* out_flags);

/*!
 * \brief Query exact buffer sizes required by ``FLC_BoosterTreesToDataFrameVector`` (supports both
 *        scalar and vector-leaf models).
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration to export
 * \param num_iteration Number of iterations to export; <= 0 means all remaining iterations
 * \param[out] out_num_nodes Total number of nodes (rows in the exported dataframe)
 * \param[out] out_node_index_buf_len Total bytes required for ``out_node_index_buf``
 * \param[out] out_cat_threshold_buf_len Total bytes required for ``out_cat_threshold_buf``
 * \param[out] out_leaf_value_dim Leaf value dimension of the booster (1 for scalar, > 1 for vector leaves)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetTreesToDataFrameVectorSizes(BoosterHandle handle,
                                                               int start_iteration,
                                                               int num_iteration,
                                                               int64_t* out_num_nodes,
                                                               int64_t* out_node_index_buf_len,
                                                               int64_t* out_cat_threshold_buf_len,
                                                               int32_t* out_leaf_value_dim);

/*!
 * \brief Export scalar or vector-leaf booster trees directly into pre-allocated columnar arrays.
 *
 * Extends ``FLC_BoosterTreesToDataFrame`` with ``leaf_value_dim`` and ``out_vector_leaf_values``
 * so vector-leaf models export directly in C++ without JSON dumps.
 *
 * \note Caller must allocate ``out_vector_leaf_values`` with at least
 *       ``num_nodes * leaf_value_dim`` doubles (row-major) when ``leaf_value_dim > 1``.
 *
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterTreesToDataFrameVector(BoosterHandle handle,
                                                       int start_iteration,
                                                       int num_iteration,
                                                       int64_t num_nodes,
                                                       int64_t node_index_buf_len,
                                                       int64_t cat_threshold_buf_len,
                                                       int32_t leaf_value_dim,
                                                       int64_t* out_tree_index,
                                                       int64_t* out_node_depth,
                                                       int64_t* out_node_index_offsets,
                                                       char* out_node_index_buf,
                                                       int32_t* out_left_child_row,
                                                       int32_t* out_right_child_row,
                                                       int32_t* out_parent_row,
                                                       int32_t* out_split_feature,
                                                       double* out_split_gain,
                                                       double* out_threshold,
                                                       int64_t* out_cat_threshold_offsets,
                                                       char* out_cat_threshold_buf,
                                                       int8_t* out_decision_type,
                                                       int8_t* out_missing_direction,
                                                       int8_t* out_missing_type,
                                                       double* out_value,
                                                       double* out_vector_leaf_values,
                                                       double* out_weight,
                                                       int64_t* out_count,
                                                       uint32_t* out_flags);

/*!
 * \brief Collect all numeric split thresholds for a feature into a newly allocated buffer.
 * \param handle Handle of booster
 * \param start_iteration Start index of the iteration to scan
 * \param num_iteration Number of iterations to scan; <= 0 means all remaining iterations
 * \param feature_idx Zero-based feature index to collect thresholds for
 * \param[out] out_len Number of thresholds written to ``out_buf``
 * \param[out] out_buf Newly allocated buffer of length ``out_len`` (NULL when ``out_len == 0``);
 *                     release with ``FLC_FreeOwnedDoubleBuffer``
 * \return 0 when succeed, -1 when failure happens (e.g., ``feature_idx`` has a categorical split)
 *
 * On failure, ``*out_len`` is reset to 0 and ``*out_buf`` is reset to NULL.
 */
FALCATA_C_EXPORT int FLC_BoosterGetSplitThresholdsOwned(BoosterHandle handle,
                                                        int start_iteration,
                                                        int num_iteration,
                                                        int feature_idx,
                                                        int64_t* out_len,
                                                        double** out_buf);

/*!
 * \brief Get leaf value.
 * \param handle Handle of booster
 * \param tree_idx Index of tree
 * \param leaf_idx Index of leaf
 * \param[out] out_val Output result from the specified leaf
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetLeafValue(BoosterHandle handle,
                                               int tree_idx,
                                               int leaf_idx,
                                               double* out_val);

/*!
 * \brief Set leaf value.
 * \note This changes the model only. The scores the booster keeps for its training data and its validation data are
 *       not updated: ``FLC_BoosterGetEval``, ``FLC_BoosterGetPredict`` (the inner scores) and further training with
 *       ``FLC_BoosterUpdateOneIter`` go on using the scores computed before the change. Predictions and saved models
 *       use the new value. Validation data added after the change is scored with the current trees.
 * \param handle Handle of booster
 * \param tree_idx Index of tree
 * \param leaf_idx Index of leaf
 * \param val Leaf value
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterSetLeafValue(BoosterHandle handle,
                                               int tree_idx,
                                               int leaf_idx,
                                               double val);

/*!
 * \brief Get model feature importance.
 * \param handle Handle of booster
 * \param num_iteration Number of iterations for which feature importance is calculated, <= 0 means use all
 * \param importance_type Method of importance calculation:
 *   - ``C_API_FEATURE_IMPORTANCE_SPLIT``: result contains numbers of times the feature is used in a model;
 *   - ``C_API_FEATURE_IMPORTANCE_GAIN``: result contains total gains of splits which use the feature
 * \param[out] out_results Result array with feature importance
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterFeatureImportance(BoosterHandle handle,
                                                    int num_iteration,
                                                    int importance_type,
                                                    double* out_results);

/*!
 * \brief Get model feature importance separately for every raw output of the model (target, class, ...).
 *
 * The result is a row-major ``out_num_outputs x num_feature`` matrix. Summed over the outputs it is the importance
 * that ``FLC_BoosterFeatureImportance`` returns for the same arguments (gains up to floating-point rounding).
 *
 * - Models with one tree per output and iteration, merged and shuffled boosters included: tree ``i`` counts for output
 *   ``i % num_tree_per_iteration``.
 * - Vector-leaf models (one tree serves all outputs; ``out_num_outputs`` is the leaf dimension): each split's gain is
 *   divided between the outputs in proportion to the squared difference of its children's (Hessian-weighted mean)
 *   outputs. That is each output's own gain for ``multi_regression`` without leaf regularization (``lambda_l2``, or
 *   ``cat_l2`` on categorical splits), gradient quantization (``quant_mode``) or sketching (``sketch_method``, on by
 *   default above 16 outputs), and an approximation otherwise. ``C_API_FEATURE_IMPORTANCE_SPLIT`` is an error for these models.
 * - Composite boosters: the matrices of the tree components are added. An L2 stack has a single output.
 * \param handle Handle of booster
 * \param num_iteration Number of iterations for which feature importance is calculated, <= 0 means use all
 * \param importance_type ``C_API_FEATURE_IMPORTANCE_SPLIT`` or ``C_API_FEATURE_IMPORTANCE_GAIN``
 * \param buffer_len Number of doubles ``out_results`` can hold; nothing is written to it when this is too small
 * \param[out] out_len Number of doubles in the result, ``out_num_outputs * num_feature``
 * \param[out] out_num_outputs Number of outputs (rows)
 * \param[out] out_results Result matrix, may be NULL when ``buffer_len`` is 0
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterFeatureImportancePerOutput(BoosterHandle handle,
                                                           int num_iteration,
                                                           int importance_type,
                                                           int64_t buffer_len,
                                                           int64_t* out_len,
                                                           int* out_num_outputs,
                                                           double* out_results);

/*!
 * \brief Get model upper bound value.
 * \param handle Handle of booster
 * \param[out] out_results Result pointing to max value
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetUpperBoundValue(BoosterHandle handle,
                                                     double* out_results);

/*!
 * \brief Get model lower bound value.
 * \param handle Handle of booster
 * \param[out] out_results Result pointing to min value
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterGetLowerBoundValue(BoosterHandle handle,
                                                     double* out_results);

/*!
 * \brief Initialize the network.
 * \param machines List of machines in format 'ip1:port1,ip2:port2'
 * \param local_listen_port TCP listen port for local machines
 * \param listen_time_out Socket time-out in minutes
 * \param num_machines Total number of machines
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NetworkInit(const char* machines,
                                       int local_listen_port,
                                       int listen_time_out,
                                       int num_machines);

/*!
 * \brief Finalize the network.
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NetworkFree();

/*!
 * \brief Initialize the network with external collective functions.
 * \param num_machines Total number of machines
 * \param rank Rank of local machine
 * \param reduce_scatter_ext_fun The external reduce-scatter function
 * \param allgather_ext_fun The external allgather function
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NetworkInitWithFunctions(int num_machines,
                                                    int rank,
                                                    void* reduce_scatter_ext_fun,
                                                    void* allgather_ext_fun);

/*!
 * \brief Set maximum number of threads used by Falcata routines in this process.
 * \param num_threads maximum number of threads used by Falcata. -1 means defaulting to omp_get_num_threads().
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SetMaxThreads(int num_threads);

/*!
 * \brief Get current maximum number of threads used by Falcata routines in this process.
 * \param[out] out current maximum number of threads used by Falcata. -1 means defaulting to omp_get_num_threads().
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_GetMaxThreads(int* out);

/*!
 * \brief Compute sparse oblique linear projections of a dense matrix on CPU.
 *
 * For each row ``i`` and projection ``j`` with terms ``t`` in ``[proj_offsets[j], proj_offsets[j + 1])``:
 * ``v = float32(data[i, col])``; if ``isnan(v)``, ``v = center[col]``;
 * ``Z[i, j] = sum_t ((v - center[col]) / scale[col]) * proj_weights[t]`` (accumulated in float32, cast to ``out_dtype``).
 * When ``copy_orig == 1``, writes ``[X, Z]`` into ``out`` of shape ``(nrow, ncol + num_proj)`` in a single fused pass;
 * when ``copy_orig == 0``, writes ``Z`` into ``out`` of shape ``(nrow, num_proj)``.
 *
 * \param data Pointer to element ``(0, 0)`` of the input matrix
 * \param data_type Input element type (``C_API_DTYPE_FLOAT32``, ``C_API_DTYPE_FLOAT64``, ``C_API_DTYPE_INT32``,
 *                  ``C_API_DTYPE_INT64``, ``C_API_DTYPE_INT8``, ``C_API_DTYPE_INT16``, ``C_API_DTYPE_UINT8``,
 *                  ``C_API_DTYPE_UINT16`` or ``C_API_DTYPE_FLOAT16``)
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of original feature columns (>= 0)
 * \param row_stride Stride between consecutive rows in elements (may be negative)
 * \param col_stride Stride between consecutive columns in elements (may be negative)
 * \param num_proj Number of oblique projections (>= 0)
 * \param proj_offsets Monotonic offset array of length ``num_proj + 1`` with ``proj_offsets[0] == 0``
 * \param proj_cols Flattened feature indices of length ``proj_offsets[num_proj]``, each in ``[0, ncol)``
 * \param proj_weights Flattened float32 projection weights of length ``proj_offsets[num_proj]``
 * \param center Per-feature float32 medians of length ``ncol``
 * \param scale Per-feature float32 robust scales of length ``ncol``
 * \param copy_orig 1 to write ``[X, Z]`` of width ``ncol + num_proj``, 0 to write only ``Z`` of width ``num_proj``
 * \param out_dtype Output element type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param[out] out Pre-allocated C-contiguous output buffer
 * \param num_threads Maximum OpenMP threads to use (<= 0 uses ``OMP_NUM_THREADS()``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliqueTransform(const void* data,
                                          int data_type,
                                          int64_t nrow,
                                          int32_t ncol,
                                          int64_t row_stride,
                                          int64_t col_stride,
                                          int32_t num_proj,
                                          const int64_t* proj_offsets,
                                          const int32_t* proj_cols,
                                          const float* proj_weights,
                                          const float* center,
                                          const float* scale,
                                          int copy_orig,
                                          int out_dtype,
                                          void* out,
                                          int num_threads);

/*!
 * \brief Apply a sparse oblique projection pool to a 2-D GPU matrix natively in CUDA.
 *
 * ``data`` and ``out`` are non-overlapping CUDA device (or managed) pointers; the projection
 * metadata (``proj_offsets``, ``proj_cols``, ``proj_weights``, ``center``, ``scale``) are host
 * pointers uploaded in a single packed transfer. Writes ``[X, Z]`` (when ``copy_orig=1``)
 * or ``Z`` (when ``copy_orig=0``) in one fused GPU pass with no CuPy or NVRTC dependency.
 * Stream-ordered on ``cuda_stream``; fails cleanly if ``cuda_stream`` is actively capturing a CUDA graph.
 *
 * \param data Pointer to element (0, 0) of the 2-D input matrix on the CUDA device
 * \param data_type Input element type (same 9 dtypes supported by ``FLC_ObliqueTransform``)
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of original feature columns (>= 0)
 * \param row_stride Stride between consecutive rows in elements (may be negative)
 * \param col_stride Stride between consecutive columns in elements (may be negative)
 * \param num_proj Number of oblique projections (>= 0)
 * \param proj_offsets Host monotonic offset array of length ``num_proj + 1`` with ``proj_offsets[0] == 0``
 * \param proj_cols Host flattened feature indices of length ``proj_offsets[num_proj]``, each in ``[0, ncol)``
 * \param proj_weights Host flattened float32 projection weights of length ``proj_offsets[num_proj]``
 * \param center Host per-feature float32 medians of length ``ncol``
 * \param scale Host per-feature float32 robust scales of length ``ncol``
 * \param copy_orig 1 to write ``[X, Z]`` of width ``ncol + num_proj``, 0 to write only ``Z`` of width ``num_proj``
 * \param out_dtype Output element type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param[out] out Pre-allocated C-contiguous CUDA device output buffer
 * \param device_id CUDA device ordinal (< 0 infers from ``data``/``out`` or current device)
 * \param cuda_stream Optional ``cudaStream_t`` cast to ``void*`` (NULL uses the default stream)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliqueTransformCUDA(const void* data,
                                              int data_type,
                                              int64_t nrow,
                                              int32_t ncol,
                                              int64_t row_stride,
                                              int64_t col_stride,
                                              int32_t num_proj,
                                              const int64_t* proj_offsets,
                                              const int32_t* proj_cols,
                                              const float* proj_weights,
                                              const float* center,
                                              const float* scale,
                                              int copy_orig,
                                              int out_dtype,
                                              void* out,
                                              int device_id,
                                              void* cuda_stream);

/*!
 * \brief Apply a sparse oblique projection pool on Apple Silicon Metal GPU.
 *
 * Computes the same robust-scaled sparse projections as ``FLC_ObliqueTransform`` using
 * native Metal compute kernels over unified memory, writing the result to ``out``.
 *
 * \param data Pointer to element (0, 0) of the 2-D host input matrix
 * \param data_type Input element type (same 9 dtypes supported by ``FLC_ObliqueTransform``)
 * \param nrow Number of rows
 * \param ncol Number of input columns
 * \param row_stride Element stride between consecutive rows
 * \param col_stride Element stride between consecutive columns
 * \param num_proj Number of oblique projections to compute
 * \param proj_offsets CSR offsets of length ``num_proj + 1``
 * \param proj_cols Column indices of length ``proj_offsets[num_proj]``
 * \param proj_weights Projection weights of length ``proj_offsets[num_proj]``
 * \param center Per-feature robust center of length ``ncol``
 * \param scale Per-feature robust scale of length ``ncol``
 * \param copy_orig Non-zero to copy the ``ncol`` original columns before projections
 * \param out_dtype Output element type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param[out] out Pre-allocated C-contiguous host output buffer
 * \param device_id Metal GPU device ordinal (>= 0)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliqueTransformMetal(const void* data,
                                               int data_type,
                                               int64_t nrow,
                                               int32_t ncol,
                                               int64_t row_stride,
                                               int64_t col_stride,
                                               int32_t num_proj,
                                               const int64_t* proj_offsets,
                                               const int32_t* proj_cols,
                                               const float* proj_weights,
                                               const float* center,
                                               const float* scale,
                                               int copy_orig,
                                               int out_dtype,
                                               void* out,
                                               int device_id);

/*!
 * \brief Fit a sparse oblique projection pool natively in C++ (with optional CUDA sample gather).
 *
 * Samples up to ``sample_rows`` distinct rows without replacement, computes per-feature
 * robust ``center`` (nanmedian) and ``scale`` (IQR, falling back to 1.0 when <= 0 or non-finite),
 * and draws ``num_proj`` deterministic sparse projections (geometric around ``density``, floored
 * at 2, capped at ``ncol``, sorted distinct feature indices, uniform weights in ``[-1, 1]``).
 * Host and CUDA device inputs with the same values produce bit-identical pools.
 *
 * Call ``FLC_ObliquePoolFitFree`` to release ``*out_proj_cols`` and ``*out_proj_weights``.
 *
 * \param data Pointer to element (0, 0) of the 2-D input matrix (host or CUDA device)
 * \param data_type Input element type (same 9 dtypes supported by ``FLC_ObliqueTransform``)
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of original feature columns (>= 2)
 * \param row_stride Stride between consecutive rows in elements (may be negative)
 * \param col_stride Stride between consecutive columns in elements (may be negative)
 * \param is_device_data 0 if ``data`` is host memory, 1 if ``data`` is CUDA device memory
 * \param device_id CUDA device ordinal when ``is_device_data == 1`` (< 0 infers from ``data``)
 * \param cuda_stream Optional ``cudaStream_t`` cast to ``void*`` when ``is_device_data == 1``
 * \param num_proj Number of oblique projections (> 0)
 * \param density Average number of features per projection (>= 1.0)
 * \param seed Deterministic 64-bit PRNG seed
 * \param sample_rows Maximum number of rows sampled to estimate median/IQR (> 0)
 * \param num_threads Maximum OpenMP threads to use (<= 0 uses ``OMP_NUM_THREADS()``)
 * \param[out] out_center Pre-allocated host float64 array of length ``ncol``
 * \param[out] out_scale Pre-allocated host float64 array of length ``ncol``
 * \param[out] out_proj_offsets Pre-allocated host int64 array of length ``num_proj + 1``
 * \param[out] out_proj_cols Receives heap-allocated int32 array of length ``*out_total_terms``
 * \param[out] out_proj_weights Receives heap-allocated float64 array of length ``*out_total_terms``
 * \param[out] out_total_terms Receives total number of projection terms (``out_proj_offsets[num_proj]``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliquePoolFit(const void* data,
                                        int data_type,
                                        int64_t nrow,
                                        int32_t ncol,
                                        int64_t row_stride,
                                        int64_t col_stride,
                                        int is_device_data,
                                        int device_id,
                                        void* cuda_stream,
                                        int32_t num_proj,
                                        double density,
                                        uint64_t seed,
                                        int64_t sample_rows,
                                        int num_threads,
                                        double* out_center,
                                        double* out_scale,
                                        int64_t* out_proj_offsets,
                                        int32_t** out_proj_cols,
                                        double** out_proj_weights,
                                        int64_t* out_total_terms);

/*!
 * \brief Fit a hybrid supervised Ridge + sparse random oblique projection pool natively in C++.
 *
 * Fits the first ``round(num_proj * supervised_fraction)`` projections by solving small
 * regularized Ridge subproblems ``(Z^T Z + (ridge_lambda * m) I) w = Z^T y_c`` on random sparse
 * feature subsets and row subsamples against target ``y``, normalizing each weight vector to unit
 * L2 norm; the remaining projections use uniform random weights in ``[-1, 1]``. When
 * ``supervised_fraction == 0.0`` or ``y == NULL``, matches ``FLC_ObliquePoolFit`` bit-identically.
 * Call ``FLC_ObliquePoolFitFree`` to release ``*out_proj_cols`` and ``*out_proj_weights``.
 *
 * \param data Pointer to element (0, 0) of the 2-D input matrix (host or CUDA device)
 * \param data_type Input element type (same 9 dtypes supported by ``FLC_ObliqueTransform``)
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of original feature columns (>= 2)
 * \param row_stride Stride between consecutive rows in elements (may be negative)
 * \param col_stride Stride between consecutive columns in elements (may be negative)
 * \param is_device_data 0 if ``data`` is host memory, 1 if ``data`` is CUDA device memory
 * \param device_id CUDA device ordinal when ``is_device_data == 1`` (< 0 infers from ``data``)
 * \param cuda_stream Optional ``cudaStream_t`` cast to ``void*`` when ``is_device_data == 1``
 * \param y Optional host float64 target array of length ``nrow`` (NULL falls back to unsupervised)
 * \param num_proj Number of oblique projections (> 0)
 * \param density Average number of features per projection (>= 1.0)
 * \param supervised_fraction Fraction of projections fit via supervised Ridge in ``[0.0, 1.0]``
 * \param ridge_lambda Positive Ridge regularization strength (> 0.0)
 * \param seed Deterministic 64-bit PRNG seed
 * \param sample_rows Maximum number of rows sampled to estimate median/IQR (> 0)
 * \param num_threads Maximum OpenMP threads to use (<= 0 uses ``OMP_NUM_THREADS()``)
 * \param[out] out_center Pre-allocated host float64 array of length ``ncol``
 * \param[out] out_scale Pre-allocated host float64 array of length ``ncol``
 * \param[out] out_proj_offsets Pre-allocated host int64 array of length ``num_proj + 1``
 * \param[out] out_proj_cols Receives heap-allocated int32 array of length ``*out_total_terms``
 * \param[out] out_proj_weights Receives heap-allocated float64 array of length ``*out_total_terms``
 * \param[out] out_total_terms Receives total number of projection terms (``out_proj_offsets[num_proj]``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliquePoolFitSupervised(const void* data,
                                                  int data_type,
                                                  int64_t nrow,
                                                  int32_t ncol,
                                                  int64_t row_stride,
                                                  int64_t col_stride,
                                                  int is_device_data,
                                                  int device_id,
                                                  void* cuda_stream,
                                                  const double* y,
                                                  int32_t num_proj,
                                                  double density,
                                                  double supervised_fraction,
                                                  double ridge_lambda,
                                                  uint64_t seed,
                                                  int64_t sample_rows,
                                                  int num_threads,
                                                  double* out_center,
                                                  double* out_scale,
                                                  int64_t* out_proj_offsets,
                                                  int32_t** out_proj_cols,
                                                  double** out_proj_weights,
                                                  int64_t* out_total_terms);

/*!
 * \brief Compute per-row missingness summary counts ``[total_na, block_0_na, ..., block_{B-1}_na]``.
 *
 * Matches the embedded NA summary computed by ``EmbeddedObliquePool`` on CPU and CUDA bit-for-bit.
 *
 * \param data Pointer to element (0, 0) of the 2-D host input matrix
 * \param data_type Input element type (same 9 dtypes supported by ``FLC_ObliqueTransform``)
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of input columns to scan for NaN (>= 1)
 * \param row_stride Stride between consecutive rows in elements
 * \param col_stride Stride between consecutive columns in elements
 * \param na_blocks Number of equal column-index blocks in ``[1, 32]``
 * \param out_dtype Output dtype (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param[out] out Pre-allocated contiguous row-major host output buffer of shape ``(nrow, 1 + na_blocks)``
 * \param num_threads Maximum OpenMP threads to use (<= 0 uses ``OMP_NUM_THREADS()``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ComputeMissingSummary(const void* data,
                                               int data_type,
                                               int64_t nrow,
                                               int32_t ncol,
                                               int64_t row_stride,
                                               int64_t col_stride,
                                               int32_t na_blocks,
                                               int out_dtype,
                                               void* out,
                                               int num_threads);

/*!
 * \brief Free buffers allocated by ``FLC_ObliquePoolFit``, ``FLC_ObliquePoolFitSupervised``,
 *        or ``FLC_ObliquePoolFitRankGauss``.
 * \param proj_cols Pointer returned via ``out_proj_cols`` (may be NULL)
 * \param proj_weights Pointer returned via ``out_proj_weights`` (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliquePoolFitFree(int32_t* proj_cols,
                                            double* proj_weights);

/*!
 * \brief Free RankGauss knot buffers allocated by ``FLC_ObliquePoolFitRankGauss``.
 * \param rg_knots_x Pointer returned via ``out_rg_knots_x`` (may be NULL)
 * \param rg_knots_z Pointer returned via ``out_rg_knots_z`` (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliquePoolFitRankGaussFree(double* rg_knots_x,
                                                     double* rg_knots_z);

/*!
 * \brief Fit an oblique projection pool with optional supervised Ridge hyperplanes and
 *        per-column monotone piecewise-linear RankGauss quantile-normal knots (up to 64 knots per column).
 *
 * Call ``FLC_ObliquePoolFitFree`` to release ``*out_proj_cols`` / ``*out_proj_weights``, and
 * ``FLC_ObliquePoolFitRankGaussFree`` to release ``*out_rg_knots_x`` / ``*out_rg_knots_z``.
 *
 * \param data Input matrix pointer (host or CUDA device when ``is_device_data == 1``)
 * \param data_type Element type code (``C_API_DTYPE_*``)
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of features (>= 2)
 * \param row_stride Stride between consecutive rows in elements
 * \param col_stride Stride between consecutive columns in elements
 * \param is_device_data 0 for host memory, 1 for CUDA device memory
 * \param device_id CUDA device ordinal (< 0 to infer from pointer)
 * \param cuda_stream Optional CUDA stream handle (NULL for default stream)
 * \param y Optional target vector of length ``nrow`` for supervised Ridge projections (may be NULL)
 * \param num_proj Number of oblique projections to fit (> 0)
 * \param density Target feature subset density per projection (>= 1.0)
 * \param supervised_fraction Fraction of projections fitted via Ridge regression in ``[0, 1]``
 * \param ridge_lambda Positive L2 regularization coefficient for supervised Ridge projections
 * \param rank_gauss_mode RankGauss mode: 0 (off), 1 (auto for skewed/heavy-tailed/spiky columns), 2 (all continuous columns)
 * \param sample_seed Deterministic PRNG seed for row sampling when ``nrow > sample_rows`` (use a common seed across multi-scale chunks so all chunks share identical normalization/knots; pass ``seed`` for single-chunk fits)
 * \param seed Deterministic PRNG seed for projection subset and weight generation
 * \param sample_rows Maximum rows sampled for quantile/RankGauss/median/IQR estimation (> 0)
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_center Preallocated buffer of length ``ncol`` receiving feature medians
 * \param[out] out_scale Preallocated buffer of length ``ncol`` receiving feature IQRs
 * \param[out] out_proj_offsets Preallocated buffer of length ``num_proj + 1`` receiving CSR offsets
 * \param[out] out_proj_cols Output pointer receiving heap-allocated projection column indices
 * \param[out] out_proj_weights Output pointer receiving heap-allocated projection weights
 * \param[out] out_total_terms Output pointer receiving total projection term count
 * \param[out] out_rg_offsets Preallocated buffer of length ``ncol + 1`` receiving RankGauss knot CSR offsets (all zeros when no column qualifies; nullable when ``rank_gauss_mode == 0``)
 * \param[out] out_rg_knots_x Output pointer receiving heap-allocated RankGauss input x-knots (set to NULL when 0 columns qualify; nullable when ``rank_gauss_mode == 0``)
 * \param[out] out_rg_knots_z Output pointer receiving heap-allocated RankGauss normal z-knots (set to NULL when 0 columns qualify; nullable when ``rank_gauss_mode == 0``)
 * \param[out] out_total_rg_knots Output pointer receiving total RankGauss knot count (0 when no column qualifies; nullable when ``rank_gauss_mode == 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliquePoolFitRankGauss(const void* data,
                                                 int data_type,
                                                 int64_t nrow,
                                                 int32_t ncol,
                                                 int64_t row_stride,
                                                 int64_t col_stride,
                                                 int is_device_data,
                                                 int device_id,
                                                 void* cuda_stream,
                                                 const double* y,
                                                 int32_t num_proj,
                                                 double density,
                                                 double supervised_fraction,
                                                 double ridge_lambda,
                                                 int rank_gauss_mode,
                                                 uint64_t sample_seed,
                                                 uint64_t seed,
                                                 int64_t sample_rows,
                                                 int num_threads,
                                                 double* out_center,
                                                 double* out_scale,
                                                 int64_t* out_proj_offsets,
                                                 int32_t** out_proj_cols,
                                                 double** out_proj_weights,
                                                 int64_t* out_total_terms,
                                                 int64_t* out_rg_offsets,
                                                 double** out_rg_knots_x,
                                                 double** out_rg_knots_z,
                                                 int64_t* out_total_rg_knots);

/*!
 * \brief Evaluate sparse oblique projections on CPU with optional per-column RankGauss knot normalization.
 *
 * \param data Input feature matrix pointer
 * \param data_type Element type code (``C_API_DTYPE_*``)
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of input columns (>= 0)
 * \param row_stride Stride between consecutive rows in elements
 * \param col_stride Stride between consecutive columns in elements
 * \param num_proj Number of oblique projections (>= 0)
 * \param proj_offsets CSR offsets of length ``num_proj + 1``
 * \param proj_cols Projection column indices of length ``proj_offsets[num_proj]``
 * \param proj_weights Projection float32 weights of length ``proj_offsets[num_proj]``
 * \param center Per-column float32 medians of length ``ncol``
 * \param scale Per-column float32 scales of length ``ncol``
 * \param rg_offsets Optional CSR offsets of length ``ncol + 1`` for RankGauss knots (per-column count must be 0 or in ``[2, 64]``; nullable)
 * \param rg_knots_x Optional float32 input x-knots of length ``rg_offsets[ncol]``, strictly ascending within each column (nullable only when ``rg_offsets == NULL`` or ``rg_offsets[ncol] == 0``)
 * \param rg_knots_z Optional finite float32 normal z-knots of length ``rg_offsets[ncol]``, non-decreasing within each column (nullable only when ``rg_offsets == NULL`` or ``rg_offsets[ncol] == 0``)
 * \param copy_orig 1 to write ``[raw | proj]``, 0 to write ``[proj]`` only
 * \param out_dtype Output element type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param[out] out Output row-major matrix pointer
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliqueTransformRankGauss(const void* data,
                                                   int data_type,
                                                   int64_t nrow,
                                                   int32_t ncol,
                                                   int64_t row_stride,
                                                   int64_t col_stride,
                                                   int32_t num_proj,
                                                   const int64_t* proj_offsets,
                                                   const int32_t* proj_cols,
                                                   const float* proj_weights,
                                                   const float* center,
                                                   const float* scale,
                                                   const int64_t* rg_offsets,
                                                   const float* rg_knots_x,
                                                   const float* rg_knots_z,
                                                   int copy_orig,
                                                   int out_dtype,
                                                   void* out,
                                                   int num_threads);

/*!
 * \brief Evaluate sparse oblique projections on CUDA with optional per-column RankGauss knot normalization.
 *
 * \param data Input CUDA device matrix pointer
 * \param data_type Element type code (``C_API_DTYPE_*``)
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of input columns (>= 0)
 * \param row_stride Stride between consecutive rows in elements
 * \param col_stride Stride between consecutive columns in elements
 * \param num_proj Number of oblique projections (>= 0)
 * \param proj_offsets Host CSR offsets of length ``num_proj + 1``
 * \param proj_cols Host projection column indices of length ``proj_offsets[num_proj]``
 * \param proj_weights Host projection float32 weights of length ``proj_offsets[num_proj]``
 * \param center Host per-column float32 medians of length ``ncol``
 * \param scale Host per-column float32 scales of length ``ncol``
 * \param rg_offsets Optional host CSR offsets of length ``ncol + 1`` for RankGauss knots (per-column count must be 0 or in ``[2, 64]``; nullable)
 * \param rg_knots_x Optional host float32 input x-knots of length ``rg_offsets[ncol]``, strictly ascending within each column (nullable only when ``rg_offsets == NULL`` or ``rg_offsets[ncol] == 0``)
 * \param rg_knots_z Optional host finite float32 normal z-knots of length ``rg_offsets[ncol]``, non-decreasing within each column (nullable only when ``rg_offsets == NULL`` or ``rg_offsets[ncol] == 0``)
 * \param copy_orig 1 to write ``[raw | proj]``, 0 to write ``[proj]`` only
 * \param out_dtype Output element type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param[out] out Output CUDA device row-major matrix pointer
 * \param device_id CUDA device ordinal (< 0 to infer from pointer)
 * \param cuda_stream Optional CUDA stream handle (NULL for default stream)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliqueTransformCUDARankGauss(const void* data,
                                                       int data_type,
                                                       int64_t nrow,
                                                       int32_t ncol,
                                                       int64_t row_stride,
                                                       int64_t col_stride,
                                                       int32_t num_proj,
                                                       const int64_t* proj_offsets,
                                                       const int32_t* proj_cols,
                                                       const float* proj_weights,
                                                       const float* center,
                                                       const float* scale,
                                                       const int64_t* rg_offsets,
                                                       const float* rg_knots_x,
                                                       const float* rg_knots_z,
                                                       int copy_orig,
                                                       int out_dtype,
                                                       void* out,
                                                       int device_id,
                                                       void* cuda_stream);

/*!
 * \brief Apply a sparse oblique projection pool with optional RankGauss tables on Apple Silicon Metal GPU.
 *
 * \param data Pointer to element (0, 0) of the 2-D host input matrix
 * \param data_type Input element type (same 9 dtypes supported by ``FLC_ObliqueTransform``)
 * \param nrow Number of rows
 * \param ncol Number of input columns
 * \param row_stride Element stride between consecutive rows
 * \param col_stride Element stride between consecutive columns
 * \param num_proj Number of oblique projections to compute
 * \param proj_offsets CSR offsets of length ``num_proj + 1``
 * \param proj_cols Column indices of length ``proj_offsets[num_proj]``
 * \param proj_weights Projection weights of length ``proj_offsets[num_proj]``
 * \param center Per-feature robust center of length ``ncol``
 * \param scale Per-feature robust scale of length ``ncol``
 * \param rg_offsets Optional CSR knot offsets of length ``ncol + 1`` (NULL to disable RankGauss)
 * \param rg_knots_x Optional ascending x-knot coordinates
 * \param rg_knots_z Optional non-decreasing z-knot values
 * \param copy_orig Non-zero to copy the ``ncol`` original columns before projections
 * \param out_dtype Output element type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param[out] out Pre-allocated C-contiguous host output buffer
 * \param device_id Metal GPU device ordinal (>= 0)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliqueTransformMetalRankGauss(const void* data,
                                                        int data_type,
                                                        int64_t nrow,
                                                        int32_t ncol,
                                                        int64_t row_stride,
                                                        int64_t col_stride,
                                                        int32_t num_proj,
                                                        const int64_t* proj_offsets,
                                                        const int32_t* proj_cols,
                                                        const float* proj_weights,
                                                        const float* center,
                                                        const float* scale,
                                                        const int64_t* rg_offsets,
                                                        const float* rg_knots_x,
                                                        const float* rg_knots_z,
                                                        int copy_orig,
                                                        int out_dtype,
                                                        void* out,
                                                        int device_id);

/*!
 * \brief Query whether ``device="auto"`` oblique transforms should dispatch to Metal.
 *
 * Evaluates the calibrated Apple Silicon UMA crossover policy so all bindings (Python, R,
 * C/C++) share the exact same automatic Metal-vs-CPU routing decision. Always sets
 * ``*out_use_metal = 0`` on builds without Metal support or without a Metal GPU.
 *
 * \param nrow Number of input rows (>= 0)
 * \param ncol Number of input columns (>= 0)
 * \param total_terms Total non-zero projection terms ``proj_offsets[num_proj]`` (>= 0)
 * \param has_rank_gauss Non-zero when RankGauss knot normalization is active
 * \param data_type Input element type (``C_API_DTYPE_*``)
 * \param out_dtype Output element type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param is_c_contiguous Non-zero when the input matrix is C-contiguous
 * \param[out] out_use_metal Receives 1 if Metal should be used, 0 for CPU
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ObliqueShouldUseMetal(int64_t nrow,
                                               int32_t ncol,
                                               int64_t total_terms,
                                               int has_rank_gauss,
                                               int data_type,
                                               int out_dtype,
                                               int is_c_contiguous,
                                               int* out_use_metal);

/*!
 * \brief Attach an embedded sparse oblique projection pool directly to a Booster.
 *
 * Once attached, CPU and CUDA prediction APIs accept ``num_raw_features`` raw input columns
 * and compute the ``num_proj`` oblique projection columns natively inside C++/CUDA without
 * external transforms or sidecar files. The pool is persisted automatically in both text
 * and ``.falb`` binary model serialization, as well as ``Clone`` and compatible merges.
 *
 * \param handle Booster handle
 * \param num_raw_features Number of raw input columns expected at predict time (>= 2)
 * \param num_proj Number of oblique projection columns appended by the model (>= 1;
 *        ``num_raw_features + num_proj`` must equal the booster's feature count)
 * \param proj_offsets CSR offsets of length ``num_proj + 1`` (monotonic, starting at 0)
 * \param proj_cols Raw input column indices of length ``proj_offsets[num_proj]`` in ``[0, num_raw_features)``
 * \param proj_weights Projection weights of length ``proj_offsets[num_proj]``
 * \param center Per-raw-feature robust center of length ``num_raw_features`` (finite)
 * \param scale Per-raw-feature robust scale of length ``num_raw_features`` (finite, > 0)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterSetObliquePool(BoosterHandle handle,
                                               int32_t num_raw_features,
                                               int32_t num_proj,
                                               const int64_t* proj_offsets,
                                               const int32_t* proj_cols,
                                               const double* proj_weights,
                                               const double* center,
                                               const double* scale);

/*!
 * \brief Attach an embedded sparse oblique projection pool with optional row-missingness summaries.
 *
 * When ``na_summary_blocks > 0``, appends ``1 + na_summary_blocks`` columns
 * ``[total_na, block_0_na, ..., block_{B-1}_na]`` immediately after the ``num_proj`` projections,
 * scanning the leading ``na_raw_limit`` (or ``num_raw_features`` if 0) raw columns for NaN on both
 * CPU and CUDA. Allows ``num_proj == 0`` when ``na_summary_blocks > 0``.
 *
 * \param handle Booster handle
 * \param num_raw_features Number of raw input columns expected at predict time (>= 1; >= 2 if ``num_proj > 0``)
 * \param num_proj Number of oblique projection columns appended (>= 0)
 * \param proj_offsets CSR offsets of length ``num_proj + 1`` (monotonic, starting at 0)
 * \param proj_cols Raw input column indices of length ``proj_offsets[num_proj]`` in ``[0, num_raw_features)``
 * \param proj_weights Projection weights of length ``proj_offsets[num_proj]``
 * \param center Per-raw-feature robust center of length ``num_raw_features`` (finite)
 * \param scale Per-raw-feature robust scale of length ``num_raw_features`` (finite, > 0)
 * \param na_summary_blocks Number of missingness summary blocks in ``[0, 32]`` (0 disables NA summary)
 * \param na_raw_limit Number of leading raw columns scanned for NaN in ``[0, num_raw_features]`` (0 means all)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterSetObliquePoolEx(BoosterHandle handle,
                                                 int32_t num_raw_features,
                                                 int32_t num_proj,
                                                 const int64_t* proj_offsets,
                                                 const int32_t* proj_cols,
                                                 const double* proj_weights,
                                                 const double* center,
                                                 const double* scale,
                                                 int32_t na_summary_blocks,
                                                 int32_t na_raw_limit);

/*!
 * \brief Attach an embedded sparse oblique projection pool v2 with optional row-missingness
 *        summaries and optional per-column monotone piecewise-linear RankGauss knots.
 *
 * When ``rg_offsets`` is non-NULL with ``rg_offsets[num_raw_features] > 0``, the pool persists as
 * ``oblique_pool`` format ``version=2`` (requiring Falcata >= 1.5); otherwise it persists as
 * backward-compatible ``version=1``.
 *
 * \param handle Booster handle
 * \param num_raw_features Number of raw input columns expected at predict time (>= 1; >= 2 if ``num_proj > 0``)
 * \param num_proj Number of oblique projection columns appended (>= 0)
 * \param proj_offsets CSR offsets of length ``num_proj + 1`` (monotonic, starting at 0)
 * \param proj_cols Raw input column indices of length ``proj_offsets[num_proj]`` in ``[0, num_raw_features)``
 * \param proj_weights Projection weights of length ``proj_offsets[num_proj]``
 * \param center Per-raw-feature robust center of length ``num_raw_features`` (finite)
 * \param scale Per-raw-feature robust scale of length ``num_raw_features`` (finite, > 0)
 * \param na_summary_blocks Number of missingness summary blocks in ``[0, 32]`` (0 disables NA summary)
 * \param na_raw_limit Number of leading raw columns scanned for NaN in ``[0, num_raw_features]`` (0 means all)
 * \param rg_offsets Optional CSR offsets of length ``num_raw_features + 1`` for RankGauss knots (per-column count must be 0 or in ``[2, 64]``; ignored when ``num_proj == 0`` or ``proj_offsets[num_proj] == 0``; nullable)
 * \param rg_knots_x Optional input x-knots of length ``rg_offsets[num_raw_features]``, strictly ascending in float32 within each column (nullable only when ``rg_offsets == NULL`` or ``rg_offsets[num_raw_features] == 0``)
 * \param rg_knots_z Optional finite normal z-knots of length ``rg_offsets[num_raw_features]``, non-decreasing within each column (nullable only when ``rg_offsets == NULL`` or ``rg_offsets[num_raw_features] == 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterSetObliquePoolV2(BoosterHandle handle,
                                                 int32_t num_raw_features,
                                                 int32_t num_proj,
                                                 const int64_t* proj_offsets,
                                                 const int32_t* proj_cols,
                                                 const double* proj_weights,
                                                 const double* center,
                                                 const double* scale,
                                                 int32_t na_summary_blocks,
                                                 int32_t na_raw_limit,
                                                 const int64_t* rg_offsets,
                                                 const double* rg_knots_x,
                                                 const double* rg_knots_z);

/*!
 * \brief Detach any embedded sparse oblique projection pool from a Booster.
 * \param handle Booster handle
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterClearObliquePool(BoosterHandle handle);

/*!
 * \brief Query whether a Booster has an embedded sparse oblique projection pool.
 * \param handle Booster handle
 * \param[out] out_has_pool Set to 1 if a pool is attached, else 0 (may be NULL)
 * \param[out] out_num_raw_features Set to raw input feature count when attached, else 0 (may be NULL)
 * \param[out] out_num_proj Set to projection count when attached, else 0 (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterHasObliquePool(BoosterHandle handle,
                                               int* out_has_pool,
                                               int32_t* out_num_raw_features,
                                               int32_t* out_num_proj);

/*! \brief Handle to a fitted CatBoost-style categorical CTR & combination pool. */
typedef void* CatCTRPoolHandle;

/*!
 * \brief Fit a CatBoost-style 1-way / 2-way categorical CTR pool and optionally transform training rows.
 *
 * When ``fold_ids`` is provided with at least 2 distinct fold IDs, computes fold-clean out-of-fold
 * target statistics (each row uses only statistics from other folds). When ``fold_ids`` is NULL (or
 * contains only a single distinct fold ID), computes Ordered Target Statistics (CatBoost OTS). In
 * both modes, the fitted pool stores full-dataset statistics for inference.
 *
 * \param data Pointer to dense input matrix (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param data_type Data type of ``data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param is_row_major 1 if ``data`` is row-major, 0 if column-major
 * \param cat_cols Array of 0-based categorical column indices of length ``num_cat_cols``
 * \param num_cat_cols Number of categorical columns (must be >= 1)
 * \param y Target values of length ``nrow``
 * \param sample_weight Optional non-negative sample weights of length ``nrow`` (may be NULL)
 * \param fold_ids Optional uint8 fold assignment array of length ``nrow`` for fold-clean OOF CTR (may be NULL)
 * \param max_order Maximum combination order (1 for 1-way only, 2 for 1-way + 2-way pairs)
 * \param max_pairs Maximum number of 2-way categorical pairs to include when ``max_order >= 2`` (< 0 defaults to 45)
 * \param priors Optional smoothing priors of length ``num_priors`` (if NULL or ``num_priors <= 0``, defaults to {1.0, 10.0})
 * \param num_priors Number of smoothing priors in ``priors`` (ignored if ``priors`` is NULL)
 * \param n_perms Number of random permutations for Ordered Target Statistics when ``fold_ids`` is NULL (<= 0 defaults to 1; > 1 averages multiple permutations)
 * \param seed Random seed for OTS permutations
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param out_dtype Output data type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param copy_orig Non-zero to write ``[raw | ctr]`` into ``out_ctr``; 0 to write CTR columns only
 * \param out_ctr Optional output buffer for transformed training rows (may be NULL for fit-only)
 * \param out_ctr_len Capacity of ``out_ctr`` in elements (must be >= ``nrow * (*out_num_cols)`` when ``out_ctr != NULL``)
 * \param[out] out_num_cols Actual output column count written per row into ``out_ctr`` (may be NULL)
 * \param[out] out_pool Output handle to the newly allocated ``CatCTRPoolHandle``; free with ``FLC_CatCTRPoolFree``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRFitTransform(const void* data,
                                            int data_type,
                                            int64_t nrow,
                                            int32_t ncol,
                                            int is_row_major,
                                            const int32_t* cat_cols,
                                            int32_t num_cat_cols,
                                            const double* y,
                                            const double* sample_weight,
                                            const uint8_t* fold_ids,
                                            int max_order,
                                            int max_pairs,
                                            const double* priors,
                                            int num_priors,
                                            int n_perms,
                                            uint64_t seed,
                                            int num_threads,
                                            int out_dtype,
                                            int copy_orig,
                                            void* out_ctr,
                                            int64_t out_ctr_len,
                                            int32_t* out_num_cols,
                                            CatCTRPoolHandle* out_pool);

/*!
 * \brief Fit a multiclass (or scalar when ``num_classes == 1``) CatBoost-style 1-way & 2-way categorical
 *        CTR pool and transform training data using fold-clean out-of-fold (when ``fold_ids != NULL``) or
 *        causal multi-permutation Ordered Target Statistics (when ``fold_ids == NULL``).
 *
 * For ``num_classes >= 2``, ``y`` must contain exact integer class indices in ``[0, num_classes)``, and each spec emits
 * ``1 + num_classes * num_priors`` features in exact class-major, prior-minor order:
 * ``[log1p(count), class0*prior0, ..., class0*prior_{P-1}, class1*prior0, ..., class_{C-1}*prior_{P-1}]``.
 * Note: when candidate 2-way pairs exceed ``max_pairs``, pair ranking inspects training labels.
 *
 * \param data Pointer to dense input matrix (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param data_type Data type of ``data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows
 * \param ncol Number of columns
 * \param is_row_major 1 if ``data`` is row-major, 0 if column-major
 * \param cat_cols Array of 0-based categorical column indices of length ``num_cat_cols``
 * \param num_cat_cols Number of categorical columns (must be >= 1)
 * \param y Target values of length ``nrow`` (exact integers in ``[0, num_classes)`` when ``num_classes >= 2``)
 * \param num_classes Number of target classes (``1`` for scalar binary/regression, or ``[2, 64]`` for multiclass)
 * \param sample_weight Optional non-negative sample weights of length ``nrow`` (may be NULL)
 * \param fold_ids Optional uint8 fold assignment array of length ``nrow`` for fold-clean OOF CTR (may be NULL)
 * \param max_order Maximum combination order (0=auto, 1 for 1-way only, 2 for 1-way + 2-way pairs)
 * \param max_pairs Maximum number of 2-way categorical pairs to include when ``max_order >= 2`` (< 0 uses auto policy)
 * \param priors Optional smoothing priors of length ``num_priors`` (may be NULL)
 * \param num_priors Number of smoothing priors in ``priors`` (< 0 uses auto policy; 0 defaults to {1.0, 10.0})
 * \param n_perms Number of random permutations for Ordered Target Statistics when ``fold_ids`` is NULL (<= 0 defaults to 1)
 * \param seed Random seed for OTS permutations
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param out_dtype Output data type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param copy_orig Non-zero to write ``[raw | ctr]`` into ``out_ctr``; 0 to write CTR columns only
 * \param out_ctr Optional output buffer for transformed training rows (may be NULL for fit-only)
 * \param out_ctr_len Capacity of ``out_ctr`` in elements (must be >= ``nrow * (*out_num_cols)`` when ``out_ctr != NULL``)
 * \param[out] out_num_cols Actual output column count written per row into ``out_ctr`` (may be NULL)
 * \param[out] out_pool Output handle to the newly allocated ``CatCTRPoolHandle``; free with ``FLC_CatCTRPoolFree``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRFitTransformMulticlass(const void* data,
                                                      int data_type,
                                                      int64_t nrow,
                                                      int32_t ncol,
                                                      int is_row_major,
                                                      const int32_t* cat_cols,
                                                      int32_t num_cat_cols,
                                                      const double* y,
                                                      int32_t num_classes,
                                                      const double* sample_weight,
                                                      const uint8_t* fold_ids,
                                                      int max_order,
                                                      int max_pairs,
                                                      const double* priors,
                                                      int num_priors,
                                                      int n_perms,
                                                      uint64_t seed,
                                                      int num_threads,
                                                      int out_dtype,
                                                      int copy_orig,
                                                      void* out_ctr,
                                                      int64_t out_ctr_len,
                                                      int32_t* out_num_cols,
                                                      CatCTRPoolHandle* out_pool);

/*!
 * \brief Transform dense rows using a previously fitted ``CatCTRPoolHandle`` on CPU.
 * \param pool_handle Fitted pool handle returned by ``FLC_CatCTRFitTransform`` or ``FLC_CatCTRFitTransformMulticlass``
 * \param data Pointer to dense input matrix (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param data_type Data type of ``data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows
 * \param ncol Number of columns (must be >= pool's ``num_raw_features``)
 * \param is_row_major 1 if ``data`` is row-major, 0 if column-major
 * \param copy_orig Non-zero to write ``[raw | ctr]``; 0 to write CTR columns only
 * \param out_dtype Output data type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param out Pre-allocated row-major output buffer
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRTransform(CatCTRPoolHandle pool_handle,
                                         const void* data,
                                         int data_type,
                                         int64_t nrow,
                                         int32_t ncol,
                                         int is_row_major,
                                         int copy_orig,
                                         int out_dtype,
                                         void* out,
                                         int num_threads);

/*!
 * \brief Extended variant of ``FLC_CatCTRTransform`` with explicit execution backend selection.
 * \param pool_handle Fitted pool handle returned by ``FLC_CatCTRFitTransform`` or ``FLC_CatCTRFitTransformEx``
 * \param data Pointer to dense input matrix (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param data_type Data type of ``data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of columns (must be >= pool's ``num_raw_features``)
 * \param is_row_major 1 if ``data`` is row-major, 0 if column-major
 * \param copy_orig Non-zero to write ``[raw | ctr]``; 0 to write CTR columns only
 * \param out_dtype Output data type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param out Pre-allocated row-major output buffer
 * \param num_threads Number of OpenMP threads (<= 0 uses default; used when CPU backend runs)
 * \param device_mode Backend selector: -1 = auto (Apple Metal when available and beneficial, else CPU), 0 = CPU, 2 = Apple Metal (1 is reserved)
 * \param gpu_device_id Reserved GPU device ordinal (must be >= 0; unused by CPU/Metal)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRTransformEx(CatCTRPoolHandle pool_handle,
                                           const void* data,
                                           int data_type,
                                           int64_t nrow,
                                           int32_t ncol,
                                           int is_row_major,
                                           int copy_orig,
                                           int out_dtype,
                                           void* out,
                                           int num_threads,
                                           int device_mode,
                                           int gpu_device_id);

/*!
 * \brief Compute strictly nested fold-clean CatCTR features for a single outer CV fold
 *        using the exact fixed 1-way/2-way/RSFC spec schema and priors of ``pool_handle``.
 *
 * Outer training rows (``outer_fold_ids[r] != target_fold``) receive inner ``inner_nfold``-fold
 * OOF CTR statistics computed strictly from outer training rows, while validation rows
 * (``outer_fold_ids[r] == target_fold``) receive full outer-training CTR lookups. Conditional on
 * the fixed spec schema, priors, and any RSFC numeric bin edges stored in ``pool_handle``, neither
 * labels ``y`` nor ``sample_weight`` on ``target_fold`` are ever read, keeping column schemas
 * bit-for-bit aligned with ``pool_handle`` for single-booster merging and compression.
 *
 * \param pool_handle Fitted pool handle supplying the fixed spec schema and priors.
 * \param data Pointer to dense input matrix (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``).
 * \param data_type Data type of ``data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``).
 * \param nrow Number of rows (>= 2).
 * \param ncol Number of columns (>= pool's ``num_raw_features``).
 * \param is_row_major 1 if ``data`` is row-major, 0 if column-major.
 * \param y Target vector of length ``nrow`` (values on ``target_fold`` are ignored).
 * \param sample_weight Optional non-negative sample weights of length ``nrow`` (nullable).
 * \param outer_fold_ids Outer CV fold labels of length ``nrow`` in ``[0, 255]``.
 * \param target_fold Outer validation fold index in ``[0, 255]``.
 * \param inner_nfold Number of inner CV folds in ``[2, 64]`` used to encode outer training rows.
 * \param seed 64-bit RNG seed for inner fold shuffling.
 * \param num_threads Number of OpenMP threads (<= 0 uses default).
 * \param out_dtype Output data type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``).
 * \param copy_orig Non-zero to write ``[raw | ctr]``; 0 to write CTR columns only.
 * \param out_ctr Pre-allocated row-major output buffer.
 * \param out_ctr_len Capacity of ``out_ctr`` in elements (must be >= ``nrow * out_width``).
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_CatCTRFitNestedFold(CatCTRPoolHandle pool_handle,
                                             const void* data,
                                             int data_type,
                                             int64_t nrow,
                                             int32_t ncol,
                                             int is_row_major,
                                             const double* y,
                                             const double* sample_weight,
                                             const uint8_t* outer_fold_ids,
                                             int target_fold,
                                             int inner_nfold,
                                             uint64_t seed,
                                             int num_threads,
                                             int out_dtype,
                                             int copy_orig,
                                             void* out_ctr,
                                             int64_t out_ctr_len);

/*!
 * \brief Fit a native CatCTRPool v3 supporting 1-way/2-way categorical CTR AND k-way Random Subset
 *        Feature Compression (RSFC) over categorical and quantile-binned numeric columns.
 *
 * Each selected spec emits ``1 + num_targets * num_priors`` features (``log1p(count)`` plus one smoothed
 * posterior per ``(target, prior)``). When ``num_cat_cols == 0`` (or ``max_order == -1``) and
 * ``max_rsfc_specs > 0``, no 1-way/2-way categorical specs are emitted; if RSFC screening retains zero
 * subsets (or ``nrow < 128``), ``*out_pool`` is set to ``NULL`` cleanly. When ``fold_ids`` is non-NULL
 * with at least two distinct fold IDs, lookup statistics and RSFC numeric bin decisions/edges are computed
 * strictly from each fold's complement; with fewer than two distinct fold IDs (or ``fold_ids == NULL``),
 * training outputs fall back to Ordered Target Statistics (OTS). Note that supervised 2-way pair ranking
 * (when candidate pairs exceed ``max_pairs``) and RSFC subset screening inspect positive-weight training
 * labels globally before computing fold-complement statistics.
 *
 * Conservative output buffer preallocation width when ``out_ctr`` is non-NULL:
 * ``(copy_orig ? ncol : 0) + (n_cat_specs + n_pair_specs + max_rsfc_specs) * (1 + num_classes * n_priors_eff)``,
 * where ``n_cat_specs = (max_order == -1 ? 0 : num_cat_cols)``, ``n_pair_specs <= min(max_pairs_eff,
 * n_cat_specs * (n_cat_specs - 1) / 2)``, and ``n_priors_eff`` is ``num_priors`` (or 3 for auto scalar,
 * 1 for auto multiclass, 2 for default ``num_priors == 0``).
 *
 * \param data Input feature matrix (row-major or column-major)
 * \param data_type Data type of ``data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows (> 0)
 * \param ncol Number of input columns (> 0)
 * \param is_row_major 1 if ``data`` is row-major, 0 if column-major
 * \param cat_cols Optional array of 0-based categorical column indices of length ``num_cat_cols`` (nullable when 0)
 * \param num_cat_cols Number of categorical columns (>= 0)
 * \param num_cols Optional array of 0-based numeric column indices eligible for RSFC binning (nullable when 0)
 * \param num_num_cols Number of numeric columns (>= 0)
 * \param y Target values of length ``nrow``
 * \param num_classes Number of classes (1 for scalar binary/regression, 2..64 for multiclass)
 * \param sample_weight Optional non-negative sample weights of length ``nrow`` (nullable)
 * \param fold_ids Optional uint8 fold IDs of length ``nrow`` for fold-clean OOF CTR and fold-complement RSFC bins (nullable)
 * \param max_order -1 (RSFC-only categorical hashing, no 1-way/2-way specs), 0 (auto), 1 (1-way only), or 2 (1-way + 2-way); ignored when ``num_cat_cols == 0``
 * \param max_pairs Maximum 2-way categorical pairs (< 0 for auto); ignored when ``num_cat_cols == 0`` or ``max_order == -1``
 * \param max_rsfc_specs Maximum number of k-way RSFC subsets to retain (0 disables RSFC; requires ``nrow >= 128``)
 * \param rsfc_min_gain Minimum 2-fold CV gain above the strongest constituent required to keep an RSFC subset (>= 0)
 * \param priors Optional array of positive smoothing priors (nullable for auto/default)
 * \param num_priors Number of smoothing priors (< 0 for auto, 0 for default {1.0, 10.0})
 * \param n_perms Number of random permutations for Ordered Target Statistics when ``fold_ids`` is NULL or has < 2 folds (>= 1)
 * \param seed Deterministic RNG seed for OTS permutations and RSFC subset sampling
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param out_dtype Output data type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param copy_orig Non-zero to write ``[raw | ctr]`` into ``out_ctr``; 0 to write CTR columns only
 * \param out_ctr Optional pre-allocated row-major output buffer (nullable for fit-only)
 * \param out_ctr_len Capacity of ``out_ctr`` in elements (must be >= ``nrow * (*out_num_cols)`` when non-null)
 * \param[out] out_num_cols Actual output column width written per row (nullable)
 * \param[out] out_pool Output handle to newly allocated ``CatCTRPoolHandle`` (NULL if 0 specs selected; free with ``FLC_CatCTRPoolFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRFitTransformV3(const void* data,
                                              int data_type,
                                              int64_t nrow,
                                              int32_t ncol,
                                              int is_row_major,
                                              const int32_t* cat_cols,
                                              int32_t num_cat_cols,
                                              const int32_t* num_cols,
                                              int32_t num_num_cols,
                                              const double* y,
                                              int32_t num_classes,
                                              const double* sample_weight,
                                              const uint8_t* fold_ids,
                                              int max_order,
                                              int max_pairs,
                                              int32_t max_rsfc_specs,
                                              double rsfc_min_gain,
                                              const double* priors,
                                              int num_priors,
                                              int n_perms,
                                              uint64_t seed,
                                              int num_threads,
                                              int out_dtype,
                                              int copy_orig,
                                              void* out_ctr,
                                              int64_t out_ctr_len,
                                              int32_t* out_num_cols,
                                              CatCTRPoolHandle* out_pool);

/*!
 * \brief Extended ``FLC_CatCTRFitTransformV3`` adding ``pair_selection_mode`` (supervised target-variance
 *        vs strictly unsupervised MI/joint-entropy pair ranking) and optional CUDA OTS execution.
 *
 * \param data Input feature matrix (row-major or column-major)
 * \param data_type Data type of ``data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows (> 0)
 * \param ncol Number of input columns (> 0)
 * \param is_row_major 1 if ``data`` is row-major, 0 if column-major
 * \param cat_cols Optional array of 0-based categorical column indices of length ``num_cat_cols`` (nullable when 0)
 * \param num_cat_cols Number of categorical columns (>= 0)
 * \param num_cols Optional array of 0-based numeric column indices eligible for RSFC binning (nullable when 0)
 * \param num_num_cols Number of numeric columns (>= 0)
 * \param y Target values of length ``nrow``
 * \param num_classes Number of classes (1 for scalar binary/regression, 2..64 for multiclass)
 * \param sample_weight Optional non-negative sample weights of length ``nrow`` (nullable)
 * \param fold_ids Optional uint8 fold IDs of length ``nrow`` for fold-clean OOF CTR and fold-complement RSFC bins (nullable)
 * \param max_order -1 (RSFC-only), 0 (auto), 1 (1-way only), or 2 (1-way + 2-way)
 * \param max_pairs Maximum 2-way categorical pairs (< 0 for auto)
 * \param pair_selection_mode 0 for supervised target-variance ranking, 1 for strictly unsupervised MI/joint-entropy ranking
 * \param max_rsfc_specs Maximum number of k-way RSFC subsets to retain (0 disables RSFC)
 * \param rsfc_min_gain Minimum 2-fold CV gain above the strongest constituent required to keep an RSFC subset (>= 0)
 * \param priors Optional array of positive smoothing priors (nullable for auto/default)
 * \param num_priors Number of smoothing priors (< 0 for auto, 0 for default ``{1.0, 10.0}``)
 * \param n_perms Number of random permutations for Ordered Target Statistics when ``fold_ids`` is NULL or has < 2 folds (>= 1)
 * \param seed Deterministic RNG seed for OTS permutations, pair subsampling, and RSFC subset sampling
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param use_cuda 1 to build the CTR tables and the OOF/OTS encodings on CUDA (pair ranking, RSFC subset screening and
 *        the full-data RSFC bin edges are computed on CPU), 0 for CPU
 * \param gpu_device_id CUDA device ordinal (used when ``use_cuda != 0``)
 * \param out_dtype Output data type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param copy_orig Non-zero to write ``[raw | ctr]`` into ``out_ctr``; 0 to write CTR columns only
 * \param out_ctr Optional pre-allocated row-major output buffer (nullable for fit-only)
 * \param out_ctr_len Capacity of ``out_ctr`` in elements (must be >= ``nrow * (*out_num_cols)`` when non-null)
 * \param[out] out_num_cols Actual output column width written per row (nullable)
 * \param[out] out_pool Output handle to newly allocated ``CatCTRPoolHandle`` (NULL if 0 specs selected; free with ``FLC_CatCTRPoolFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRFitTransformEx(const void* data,
                                              int data_type,
                                              int64_t nrow,
                                              int32_t ncol,
                                              int is_row_major,
                                              const int32_t* cat_cols,
                                              int32_t num_cat_cols,
                                              const int32_t* num_cols,
                                              int32_t num_num_cols,
                                              const double* y,
                                              int32_t num_classes,
                                              const double* sample_weight,
                                              const uint8_t* fold_ids,
                                              int max_order,
                                              int max_pairs,
                                              int pair_selection_mode,
                                              int32_t max_rsfc_specs,
                                              double rsfc_min_gain,
                                              const double* priors,
                                              int num_priors,
                                              int n_perms,
                                              uint64_t seed,
                                              int num_threads,
                                              int use_cuda,
                                              int gpu_device_id,
                                              int out_dtype,
                                              int copy_orig,
                                              void* out_ctr,
                                              int64_t out_ctr_len,
                                              int32_t* out_num_cols,
                                              CatCTRPoolHandle* out_pool);

/*!
 * \brief Fit a CatBoost-style 1-way + 2-way categorical CTR pool and emit ``n_perms`` separate
 *        strictly causal Ordered Target Statistics training views (one per random permutation,
 *        without cross-permutation LOO averaging). When ``use_cuda != 0`` on CUDA builds, runs
 *        on GPU via CUB radix sort and segmented exclusive prefix scan.
 *
 * \param data Input feature matrix (``float32`` or ``float64``)
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows (> 0)
 * \param ncol Number of columns (> 0)
 * \param is_row_major 1 for C-contiguous row-major, 0 for column-major
 * \param cat_cols Array of categorical column indices in ``[0, ncol)``
 * \param num_cat_cols Number of categorical columns (> 0)
 * \param y Target values of length ``nrow``
 * \param num_classes 1 for binary/regression, or ``2..64`` for multiclass integer labels
 * \param sample_weight Optional non-negative sample weights of length ``nrow`` (nullable)
 * \param max_order 0 (auto), 1 (1-way), or 2 (1-way + 2-way)
 * \param max_pairs Maximum number of 2-way pairs (-1 for auto)
 * \param priors Smoothing priors array (each > 0), or NULL for default/auto
 * \param num_priors Number of priors (-1 for auto, 0 for default ``{1.0, 10.0}``)
 * \param n_perms Number of independent causal permutations (>= 1)
 * \param seed Random seed for permutation generation
 * \param num_threads OpenMP thread count (0 for default)
 * \param use_cuda 1 to run GPU segmented prefix scan on CUDA builds, 0 for CPU
 * \param gpu_device_id CUDA device ordinal (used when ``use_cuda != 0``)
 * \param out_dtype ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param copy_orig 1 to copy raw columns into ``[0, ncol)`` of every output buffer, 0 for CTR only
 * \param out_perms Array of ``n_perms`` host output buffers (or NULL to fit pool only)
 * \param out_perm_len Element capacity of each ``out_perms[p]`` buffer (>= ``nrow * (*out_num_cols)``)
 * \param[out] out_num_cols Output column width written per row (nullable)
 * \param[out] out_pool Output handle to fitted ``CatCTRPoolHandle`` (free with ``FLC_CatCTRPoolFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRFitOrderedPerms(const void* data,
                                               int data_type,
                                               int64_t nrow,
                                               int32_t ncol,
                                               int is_row_major,
                                               const int32_t* cat_cols,
                                               int32_t num_cat_cols,
                                               const double* y,
                                               int32_t num_classes,
                                               const double* sample_weight,
                                               int max_order,
                                               int max_pairs,
                                               const double* priors,
                                               int num_priors,
                                               int n_perms,
                                               uint64_t seed,
                                               int num_threads,
                                               int use_cuda,
                                               int gpu_device_id,
                                               int out_dtype,
                                               int copy_orig,
                                               void* const* out_perms,
                                               int64_t out_perm_len,
                                               int32_t* out_num_cols,
                                               CatCTRPoolHandle* out_pool);

/*!
 * \brief Extended ``FLC_CatCTRFitOrderedPerms`` adding ``pair_selection_mode`` (0 for supervised
 *        target-variance ranking, 1 for strictly unsupervised MI/joint-entropy ranking).
 *
 * \param data Input feature matrix (``float32`` or ``float64``)
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows (> 0)
 * \param ncol Number of columns (> 0)
 * \param is_row_major 1 for C-contiguous row-major, 0 for column-major
 * \param cat_cols Array of categorical column indices in ``[0, ncol)``
 * \param num_cat_cols Number of categorical columns (> 0)
 * \param y Target values of length ``nrow``
 * \param num_classes 1 for binary/regression, or ``2..64`` for multiclass integer labels
 * \param sample_weight Optional non-negative sample weights of length ``nrow`` (nullable)
 * \param max_order 0 (auto), 1 (1-way), or 2 (1-way + 2-way)
 * \param max_pairs Maximum number of 2-way pairs (-1 for auto)
 * \param pair_selection_mode 0 for supervised target-variance ranking, 1 for strictly unsupervised MI/joint-entropy ranking
 * \param priors Smoothing priors array (each > 0), or NULL for default/auto
 * \param num_priors Number of priors (-1 for auto, 0 for default ``{1.0, 10.0}``)
 * \param n_perms Number of independent causal permutations (>= 1)
 * \param seed Random seed for permutation generation and pair subsampling
 * \param num_threads OpenMP thread count (0 for default)
 * \param use_cuda 1 to run GPU segmented prefix scan on CUDA builds, 0 for CPU
 * \param gpu_device_id CUDA device ordinal (used when ``use_cuda != 0``)
 * \param out_dtype ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param copy_orig 1 to copy raw columns into ``[0, ncol)`` of every output buffer, 0 for CTR only
 * \param out_perms Array of ``n_perms`` host output buffers (or NULL to fit pool only)
 * \param out_perm_len Element capacity of each ``out_perms[p]`` buffer (>= ``nrow * (*out_num_cols)``)
 * \param[out] out_num_cols Output column width written per row (nullable)
 * \param[out] out_pool Output handle to fitted ``CatCTRPoolHandle`` (free with ``FLC_CatCTRPoolFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRFitOrderedPermsEx(const void* data,
                                                 int data_type,
                                                 int64_t nrow,
                                                 int32_t ncol,
                                                 int is_row_major,
                                                 const int32_t* cat_cols,
                                                 int32_t num_cat_cols,
                                                 const double* y,
                                                 int32_t num_classes,
                                                 const double* sample_weight,
                                                 int max_order,
                                                 int max_pairs,
                                                 int pair_selection_mode,
                                                 const double* priors,
                                                 int num_priors,
                                                 int n_perms,
                                                 uint64_t seed,
                                                 int num_threads,
                                                 int use_cuda,
                                                 int gpu_device_id,
                                                 int out_dtype,
                                                 int copy_orig,
                                                 void* const* out_perms,
                                                 int64_t out_perm_len,
                                                 int32_t* out_num_cols,
                                                 CatCTRPoolHandle* out_pool);

/*!
 * \brief Register ``num_views`` aligned training Dataset feature views for per-tree rotating
 *        Ordered Target Statistics (iteration ``t`` trains on ``views[t % num_views]`` without
 *        re-scoring previous trees). Pass ``num_views == 0`` (or ``views == NULL``) to clear.
 *
 * \param handle Booster handle
 * \param views Array of ``num_views`` Dataset handles aligned with the training dataset
 * \param num_views Number of feature views (0 to clear, or >= 1)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterSetFeatureViews(BoosterHandle handle,
                                                const DatasetHandle* views,
                                                int num_views);

/*!
 * \brief Query metadata of a ``CatCTRPoolHandle``.
 * \param pool_handle Fitted pool handle
 * \param[out] out_num_raw_features Number of raw input features (may be NULL)
 * \param[out] out_num_ctr_features Number of generated CTR features (may be NULL)
 * \param[out] out_num_specs Number of total 1-way, 2-way, and RSFC specs (may be NULL)
 * \param[out] out_total_entries Total lookup table entries across all specs (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRPoolGetInfo(CatCTRPoolHandle pool_handle,
                                           int32_t* out_num_raw_features,
                                           int32_t* out_num_ctr_features,
                                           int32_t* out_num_specs,
                                           int64_t* out_total_entries);

/*!
 * \brief Query the number of target channels (``1`` for scalar, ``C`` for C-class multiclass) in a ``CatCTRPoolHandle``.
 * \param pool_handle Fitted pool handle
 * \param[out] out_num_targets Number of target channels (>= 1)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRPoolGetNumTargets(CatCTRPoolHandle pool_handle,
                                                 int32_t* out_num_targets);

/*!
 * \brief Query the number of k-way RSFC specs stored in a ``CatCTRPoolHandle`` (0 for v1/v2 pools).
 * \param pool_handle Fitted pool handle
 * \param[out] out_num_rsfc_specs Number of k-way RSFC specs (>= 0)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRPoolGetNumRSFCSpecs(CatCTRPoolHandle pool_handle,
                                                   int32_t* out_num_rsfc_specs);

/*!
 * \brief Free a ``CatCTRPoolHandle`` returned by ``FLC_CatCTRFitTransform``, ``FLC_CatCTRFitTransformMulticlass``,
 *        or ``FLC_CatCTRFitTransformV3``.
 * \param pool_handle Pool handle to free (NULL is a no-op)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRPoolFree(CatCTRPoolHandle pool_handle);

/*!
 * \brief Attach (or clear when ``pool_handle`` is NULL) an embedded CatBoost CTR pool on a Booster.
 *
 * The pool is cloned into the Booster, persisted automatically in ``.txt`` and ``.falb`` model files,
 * and evaluated natively on raw inputs during both CPU and CUDA prediction (before any embedded oblique pool).
 *
 * \param handle Booster handle
 * \param pool_handle Fitted ``CatCTRPoolHandle`` to attach, or NULL to detach
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterSetCatCTRPool(BoosterHandle handle,
                                              CatCTRPoolHandle pool_handle);

/*!
 * \brief Query whether a Booster has an embedded CatBoost CTR pool.
 * \param handle Booster handle
 * \param[out] out_has_pool Set to 1 if a pool is attached, else 0 (may be NULL)
 * \param[out] out_num_raw_features Set to raw input feature count when attached, else 0 (may be NULL)
 * \param[out] out_num_ctr_features Set to generated CTR feature count when attached, else 0 (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterHasCatCTRPool(BoosterHandle handle,
                                              int* out_has_pool,
                                              int32_t* out_num_raw_features,
                                              int32_t* out_num_ctr_features);

/*!
 * \brief Create a native C++ additive-residual ``CompositeBoosting`` Booster combining an optional
 *        primary Booster and a secondary Booster (e.g., piecewise-constant primary + clipped
 *        ``linear_tree=true`` secondary) with a single final objective ``ConvertOutput`` call.
 *
 * The resulting Booster supports single-call CPU prediction, ``FLC_BoosterSaveModel`` (text),
 * ``FLC_BoosterSaveModelToBinary`` / ``FLC_BoosterSaveModelToBinaryOwned`` (``FLCC`` binary),
 * ``FLC_BoosterCreateFromModelfile``, ``FLC_BoosterCreateFromBinary``, and ``FLC_CompressAuto``.
 * Unsupported operations (raising an error): ``pred_contrib`` / TreeSHAP, ``pred_leaf``, partial
 * iteration slicing, CUDA prediction, training / refit, and ``FLC_BoosterGetLeafValue`` / ``SetLeafValue``.
 *
 * \param primary_handle Optional primary GBDT ``BoosterHandle`` (may be NULL for secondary-only)
 * \param secondary_handle Secondary GBDT ``BoosterHandle`` (must be non-NULL)
 * \param has_clip_bounds Non-zero to clamp the secondary raw margin to ``[clip_lo, clip_hi]``
 * \param clip_lo Lower clip bound (used when ``has_clip_bounds != 0``; must be finite and <= ``clip_hi``)
 * \param clip_hi Upper clip bound (used when ``has_clip_bounds != 0``; must be finite)
 * \param fallback_intercept Constant margin baseline used when ``primary_handle == NULL`` (must be finite)
 * \param objective_str Optional objective string override (e.g. ``"regression"``, ``"binary sigmoid:1"``, ``"poisson"``; NULL or empty inherits from primary/secondary)
 * \param[out] out_handle Newly allocated composite ``BoosterHandle`` (free with ``FLC_BoosterFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreateCompositeAdditive(BoosterHandle primary_handle,
                                                        BoosterHandle secondary_handle,
                                                        int has_clip_bounds,
                                                        double clip_lo,
                                                        double clip_hi,
                                                        double fallback_intercept,
                                                        const char* objective_str,
                                                        BoosterHandle* out_handle);

/*!
 * \brief Create a native C++ L2 residual stacked ``CompositeBoosting`` Booster combining an L1
 *        strided GBDT (``K`` family margins per row, with any embedded feature pools) and an L2
 *        residual GBDT with a single final objective ``ConvertOutput`` call.
 *
 * Evaluates ``fam_raw = l1(X)``, ``fam_scaled = fam_raw * sig_scale``,
 * ``z_l1 = dot(fam_scaled, weights) + intercept``, assembles the L2 feature vector
 * ``[z_l1, std(fam_scaled), min, max, spread, fam_scaled[0..K-1], X[top_col_indices]]`` natively
 * in C++, evaluates ``delta = l2_residual(meta)``, adds ``(z_l1 / sig_scale) + delta``, and
 * applies the objective transform once.
 *
 * Unsupported operations (raising an error): ``pred_contrib`` / TreeSHAP, ``pred_leaf``, partial
 * iteration slicing, CUDA prediction, training / refit, and ``FLC_BoosterGetLeafValue`` / ``SetLeafValue``.
 *
 * \param l1_strided_handle L1 strided GBDT ``BoosterHandle`` outputting ``num_weights`` margins/row
 * \param l2_residual_handle L2 residual scalar GBDT ``BoosterHandle`` expecting ``5 + num_weights + num_top_cols`` features
 * \param weights Array of ``num_weights`` finite L1 blend weights
 * \param num_weights Number of L1 families (> 0)
 * \param intercept Finite L1 linear blend intercept
 * \param sig_scale Positive finite sigmoid scale (1.0 for standard binary/regression)
 * \param top_col_indices Optional array of ``num_top_cols`` raw column indices in ``[0, num_raw_features)`` (nullable when 0)
 * \param num_top_cols Number of pass-through raw features (>= 0)
 * \param objective_str Optional objective string override (NULL or empty inherits from ``l2_residual_handle``)
 * \param[out] out_handle Newly allocated composite ``BoosterHandle`` (free with ``FLC_BoosterFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreateCompositeL2Stack(BoosterHandle l1_strided_handle,
                                                       BoosterHandle l2_residual_handle,
                                                       const double* weights,
                                                       int num_weights,
                                                       double intercept,
                                                       double sig_scale,
                                                       const int32_t* top_col_indices,
                                                       int num_top_cols,
                                                       const char* objective_str,
                                                       BoosterHandle* out_handle);

/*!
 * \brief Query whether a ``BoosterHandle`` wraps a native C++ ``CompositeBoosting``.
 *
 * \param handle Booster handle
 * \param[out] out_is_composite Set to 1 if composite, 0 otherwise (may be NULL)
 * \param[out] out_kind Set to 0 (additive_residual), 1 (l2_residual_stack), 2 (hybrid_additive), or -1 if non-composite (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterIsComposite(BoosterHandle handle,
                                            int* out_is_composite,
                                            int* out_kind);

/*!
 * \brief Assemble the dense L2 residual-stacker meta-feature matrix natively in C++ using the
 *        exact ``CompositeBoosting::ComputeL2RowCore`` formula (OpenMP-parallel across rows).
 *
 * For each row ``r``, computes ``fs[j] = (sig_scale != 1.0) ? (fam_margins[r, j] * sig_scale) : fam_margins[r, j]``,
 * ``z_l1`` (either ``dot(fs, weights) + intercept`` when ``weights != NULL`` or ``z_l1_override[r]`` when
 * ``weights == NULL``), and writes ``5 + n_families + n_top_cols`` features quantized through IEEE-754 ``float``:
 * ``[z_l1, std(fs), min(fs), max(fs), max(fs) - min(fs), fs[0..n_families-1], raw_pass[0..n_top_cols-1]]``.
 *
 * \param fam_margins Row-major ``(n_rows, n_families)`` FP64 L1 family margins (nullable only when ``n_rows == 0``)
 * \param n_rows Number of rows (``>= 0``)
 * \param n_families Number of L1 families (``> 0``)
 * \param weights Optional length-``n_families`` finite FP64 blend weights (mutually exclusive with ``z_l1_override``)
 * \param intercept Finite FP64 blend intercept (used when ``weights != NULL``)
 * \param sig_scale Positive finite FP64 sigmoid scale applied to ``fam_margins`` (1.0 when already scaled)
 * \param z_l1_override Optional length-``n_rows`` FP64 precomputed L1 margins (mutually exclusive with ``weights``)
 * \param raw_cols Optional row-major dense matrix of raw pass-through features (nullable when ``n_top_cols == 0`` or ``n_rows == 0``)
 * \param raw_dtype Data type of ``raw_cols`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``; validated when ``n_top_cols > 0``)
 * \param n_raw_cols_total Column stride of ``raw_cols`` (``>= 0``; must cover ``top_col_indices`` or ``n_top_cols`` when ``n_top_cols > 0``)
 * \param top_col_indices Optional length-``n_top_cols`` raw column indices in ``[0, n_raw_cols_total)``; when NULL, reads columns ``0..n_top_cols-1``
 * \param n_top_cols Number of raw pass-through features (``>= 0``)
 * \param num_threads OpenMP thread count (``<= 0`` uses default thread count)
 * \param[out] out_l2 Row-major output matrix of shape ``(n_rows, 5 + n_families + n_top_cols)`` of type ``out_dtype``
 * \param out_dtype Data type of ``out_l2`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param[out] out_z_l1 Optional length-``n_rows`` FP64 output receiving ``z_l1`` per row (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleBuildL2Matrix(const double* fam_margins,
                                               int64_t n_rows,
                                               int n_families,
                                               const double* weights,
                                               double intercept,
                                               double sig_scale,
                                               const double* z_l1_override,
                                               const void* raw_cols,
                                               int raw_dtype,
                                               int n_raw_cols_total,
                                               const int32_t* top_col_indices,
                                               int n_top_cols,
                                               int num_threads,
                                               void* out_l2,
                                               int out_dtype,
                                               double* out_z_l1);

/*!
 * \brief Select up to ``max_cols`` top raw feature indices by aggregated gain feature importance
 *        across all trees (``num_iteration = -1``) of one or more Boosters, sorted deterministically
 *        by ``(-total_gain, col_idx)``.
 *
 * Acquires each booster's shared read lock via ``Booster::FeatureImportance``. Note that all trees
 * in each booster are included (``best_iteration`` is not applied).
 *
 * \param boosters Array of ``num_boosters`` Booster handles (nullable when ``num_boosters == 0``)
 * \param num_boosters Number of Booster handles (``>= 0``)
 * \param num_raw_features Number of leading raw features to consider (``>= 0``)
 * \param exclude_cols Optional array of ``num_exclude_cols`` non-negative feature indices to exclude (e.g., categoricals)
 * \param num_exclude_cols Number of excluded feature indices (``>= 0``)
 * \param max_cols Maximum number of top feature indices to return (``>= 0``)
 * \param[out] out_cols Output array receiving up to ``max_cols`` selected raw feature indices
 * \param[out] out_num_cols Actual number of selected feature indices written to ``out_cols``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleSelectTopRawColsByGain(const BoosterHandle* boosters,
                                                        int num_boosters,
                                                        int num_raw_features,
                                                        const int32_t* exclude_cols,
                                                        int num_exclude_cols,
                                                        int max_cols,
                                                        int32_t* out_cols,
                                                        int32_t* out_num_cols);

/*!
 * \brief Build outer-fold-isolated inner CV fold assignments on rows where
 *        ``outer_fold_ids[i] != outer_fold``, never inspecting ``y`` or ``group_ids`` on held-out
 *        outer rows.
 *
 * When ``inner_nfold == 0`` (auto) and at least 2 distinct outer folds remain in the training split,
 * remaps the remaining outer fold IDs to ``0..(K-1)`` to preserve group/time/stratified boundaries.
 * When ``inner_nfold >= 2`` (explicit), or when fewer than 2 outer folds remain in auto mode,
 * builds ``inner_nfold`` (or 2 when auto) fresh folds via ``GroupKFold`` (when ``group_ids != NULL``),
 * stratified CV (when ``is_classification != 0`` and every class has ``>= k`` rows), or deterministic
 * modulo. Note: passing an explicit ``inner_nfold >= 2`` without ``group_ids`` rebuilds splits from
 * scratch and does not preserve implicit group/time boundaries encoded only in ``outer_fold_ids``.
 *
 * \param outer_fold_ids Length-``n_rows`` array of outer fold IDs (``uint8_t``)
 * \param n_rows Total number of rows (``>= 0``)
 * \param outer_fold Held-out outer fold ID in ``[0, 255]``
 * \param inner_nfold Target inner fold count: ``0`` for auto, or ``[2, 255]``
 * \param y Optional length-``n_rows`` FP64 labels (only read on rows where ``outer_fold_ids[i] != outer_fold``)
 * \param group_ids Optional length-``n_rows`` int64 group IDs (only read on rows where ``outer_fold_ids[i] != outer_fold``)
 * \param is_classification ``1`` for classification (enables stratified fallback), ``0`` for regression
 * \param seed Deterministic RNG seed for stratified inner folding
 * \param[out] out_inner_fids Compact output buffer receiving ``n_tr`` inner fold IDs in ascending row order
 * \param[out] out_inner_nfold Actual number of inner folds produced (``>= 2``), or ``0`` if infeasible
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BuildNestedInnerFolds(const uint8_t* outer_fold_ids,
                                               int64_t n_rows,
                                               int outer_fold,
                                               int inner_nfold,
                                               const double* y,
                                               const int64_t* group_ids,
                                               int is_classification,
                                               uint64_t seed,
                                               uint8_t* out_inner_fids,
                                               int* out_inner_nfold);

/*!
 * \brief Build a deterministic inner holdout mask for L2 residual stacker early stopping
 *        (group-aware when ``group_ids != NULL``, binary-stratified when ``is_classification != 0``,
 *        or random holdout for regression).
 *
 * \param n_train Number of training rows (``>= 0``)
 * \param y_train Optional length-``n_train`` FP64 labels (required when ``is_classification != 0 && n_train >= 2``)
 * \param group_ids Optional length-``n_train`` int64 group IDs (never splits a group across train/valid)
 * \param is_classification ``1`` for binary classification (positive defined as ``y_train[i] > 0.5``), ``0`` for regression
 * \param valid_frac Target validation fraction strictly in ``(0, 1)``
 * \param seed Deterministic RNG seed
 * \param[out] out_is_valid Length-``n_train`` output mask (``1`` = validation, ``0`` = train)
 * \param[out] out_n_valid Optional output receiving number of validation rows (``0`` if infeasible; may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BuildL2InnerEarlyStopSplit(int64_t n_train,
                                                    const double* y_train,
                                                    const int64_t* group_ids,
                                                    int is_classification,
                                                    double valid_frac,
                                                    uint64_t seed,
                                                    uint8_t* out_is_valid,
                                                    int64_t* out_n_valid);

/*!
 * \brief Serialize a ``CatCTRPoolHandle`` to a UTF-8 text string.
 *
 * Call first with ``buffer_len == 0`` (and ``out_str == NULL``) to query the required buffer
 * length ``*out_len`` (including trailing NUL byte), then allocate and call again.
 *
 * \param pool_handle Fitted pool handle
 * \param buffer_len Length of ``out_str`` buffer in bytes (0 to query required size)
 * \param[out] out_len Required buffer length in bytes (including NUL terminator)
 * \param[out] out_str Output buffer of length ``buffer_len`` (may be NULL when ``buffer_len == 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRPoolToString(CatCTRPoolHandle pool_handle,
                                            int64_t buffer_len,
                                            int64_t* out_len,
                                            char* out_str);

/*!
 * \brief Deserialize a ``CatCTRPoolHandle`` from a text string produced by ``FLC_CatCTRPoolToString``.
 * \param pool_str NUL-terminated serialized CatCTR pool string
 * \param[out] out_pool Output handle; free with ``FLC_CatCTRPoolFree``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatCTRPoolFromString(const char* pool_str,
                                              CatCTRPoolHandle* out_pool);

/*! \brief Handle to a fitted embedded FeaturePool (pairwise numeric interactions + group-by aggregations). */
typedef void* FeaturePoolHandle;

/*!
 * \brief Fit a native C++ FeaturePool (top-K pairwise numeric interactions + fold-clean empirical-Bayes
 *        group-by aggregations) and optionally transform training rows.
 *
 * If no candidate interaction or group-by pair exceeds the signal threshold, ``*out_pool`` is set to NULL
 * and ``*out_num_cols`` is set to ``copy_orig ? ncol : 0`` without error.
 *
 * \param data Pointer to dense input matrix (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param data_type Data type of ``data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows (> 0)
 * \param ncol Number of input columns (> 0)
 * \param is_row_major 1 if ``data`` is row-major, 0 if column-major
 * \param num_cols Optional array of 0-based numeric column indices of length ``num_num_cols`` (nullable when 0)
 * \param num_num_cols Number of numeric columns (>= 0)
 * \param cat_cols Optional array of 0-based categorical column indices of length ``num_cat_cols`` (nullable when 0)
 * \param num_cat_cols Number of categorical columns (>= 0)
 * \param y Optional target values of length ``nrow`` for supervised interaction selection (nullable)
 * \param num_classes Number of classes (1 for scalar regression/binary, >= 2 for multiclass ANOVA scoring)
 * \param fold_ids Optional uint8 fold assignment array of length ``nrow`` for fold-clean OOF group-by stats (nullable)
 * \param max_interactions Maximum number of pairwise numeric interaction features to emit (>= 0)
 * \param max_groupby_pairs Maximum number of ``(cat, num)`` group-by pairs to emit (5 features each in v2; >= 0)
 * \param groupby_prior Positive empirical-Bayes shrinkage prior for group-by mean/std (> 0; e.g. 5.0)
 * \param min_interaction_gain Minimum signal gain above main effects required to retain an interaction (>= 0)
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param out_dtype Output data type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param copy_orig Non-zero to write ``[input | generated]`` into ``out_buf``; 0 to write generated columns only
 * \param out_buf Optional pre-allocated row-major output buffer (nullable for fit-only)
 * \param out_buf_len Capacity of ``out_buf`` in elements (must be >= ``nrow * ((copy_orig ? ncol : 0) + max_interactions + 5 * max_groupby_pairs)`` in the worst case when non-null)
 * \param[out] out_num_cols Actual output column count written per row (nullable)
 * \param[out] out_pool Output handle to newly allocated ``FeaturePoolHandle`` (NULL if 0 features selected)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolFitTransform(const void* data,
                                                 int data_type,
                                                 int64_t nrow,
                                                 int32_t ncol,
                                                 int is_row_major,
                                                 const int32_t* num_cols,
                                                 int32_t num_num_cols,
                                                 const int32_t* cat_cols,
                                                 int32_t num_cat_cols,
                                                 const double* y,
                                                 int32_t num_classes,
                                                 const uint8_t* fold_ids,
                                                 int32_t max_interactions,
                                                 int32_t max_groupby_pairs,
                                                 double groupby_prior,
                                                 double min_interaction_gain,
                                                 int num_threads,
                                                 int out_dtype,
                                                 int copy_orig,
                                                 void* out_buf,
                                                 int64_t out_buf_len,
                                                 int32_t* out_num_cols,
                                                 FeaturePoolHandle* out_pool);

/*!
 * \brief Transform dense rows using a previously fitted ``FeaturePoolHandle`` on CPU.
 * \param pool_handle Fitted pool handle returned by ``FLC_FeaturePoolFitTransform``
 * \param data Pointer to dense input matrix (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param data_type Data type of ``data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows
 * \param ncol Number of columns (must be >= pool's ``num_input_features``)
 * \param is_row_major 1 if ``data`` is row-major, 0 if column-major
 * \param copy_orig Non-zero to write ``[input | generated]``; 0 to write generated columns only
 * \param out_dtype Output data type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param out Pre-allocated row-major output buffer
 * \param out_len Capacity of ``out`` in elements (must be >= ``nrow * ((copy_orig ? num_in : 0) + num_gen)``)
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolTransform(FeaturePoolHandle pool_handle,
                                              const void* data,
                                              int data_type,
                                              int64_t nrow,
                                              int32_t ncol,
                                              int is_row_major,
                                              int copy_orig,
                                              int out_dtype,
                                              void* out,
                                              int64_t out_len,
                                              int num_threads);

/*!
 * \brief Extended variant of ``FLC_FeaturePoolTransform`` with explicit execution backend selection.
 * \param pool_handle Fitted pool handle returned by ``FLC_FeaturePoolFitTransform`` or ``FLC_FeaturePoolFitTransformEx``
 * \param data Pointer to dense input matrix (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param data_type Data type of ``data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows (>= 0)
 * \param ncol Number of columns (must be >= pool's ``num_input_features``)
 * \param is_row_major 1 if ``data`` is row-major, 0 if column-major
 * \param copy_orig Non-zero to write ``[input | generated]``; 0 to write generated columns only
 * \param out_dtype Output data type (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param out Pre-allocated row-major output buffer
 * \param out_len Capacity of ``out`` in elements (must be >= ``nrow * ((copy_orig ? num_in : 0) + num_gen)``)
 * \param num_threads Number of OpenMP threads (<= 0 uses default; used when CPU backend runs)
 * \param device_mode Backend selector: -1 = auto (Apple Metal when available and beneficial, else CPU), 0 = CPU, 2 = Apple Metal (1 is reserved)
 * \param gpu_device_id Reserved GPU device ordinal (must be >= 0; unused by CPU/Metal)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolTransformEx(FeaturePoolHandle pool_handle,
                                                const void* data,
                                                int data_type,
                                                int64_t nrow,
                                                int32_t ncol,
                                                int is_row_major,
                                                int copy_orig,
                                                int out_dtype,
                                                void* out,
                                                int64_t out_len,
                                                int num_threads,
                                                int device_mode,
                                                int gpu_device_id);

/*!
 * \brief Query metadata of a ``FeaturePoolHandle``.
 * \param pool_handle Fitted pool handle
 * \param[out] out_num_input_features Number of input features expected by this pool (nullable)
 * \param[out] out_num_generated_features Number of generated features appended by this pool (nullable)
 * \param[out] out_num_interactions Number of pairwise numeric interaction features (nullable)
 * \param[out] out_num_groupby Number of ``(cat, num)`` group-by specs (5 features each in v2, 3 in v1; nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolGetInfo(FeaturePoolHandle pool_handle,
                                            int32_t* out_num_input_features,
                                            int32_t* out_num_generated_features,
                                            int32_t* out_num_interactions,
                                            int32_t* out_num_groupby);

/*!
 * \brief Fit a native C++/CUDA ``EmbeddedFeaturePool`` v3 (2-stage top-48 pairwise interactions, fold-clean
 *        empirical-Bayes group-by aggregations with optional low-cardinality integer dual-view, native
 *        frequency encoding, and unsupervised binary/continuous row-wise summaries) and optionally transform data.
 * \param data Pointer to dense input matrix (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param data_type Data type of ``data`` (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows
 * \param ncol Number of input columns
 * \param is_row_major 1 if ``data`` is row-major, 0 if column-major
 * \param num_cols Array of numeric column indices in ``[0, ncol)`` (nullable when ``num_num_cols == 0``)
 * \param num_num_cols Length of ``num_cols``
 * \param cat_cols Array of categorical column indices in ``[0, ncol)`` (nullable when ``num_cat_cols == 0``)
 * \param num_cat_cols Length of ``cat_cols``
 * \param y Target array of length ``nrow`` (nullable when ``max_interactions == 0``)
 * \param num_classes 1 for regression/binary, ``>= 2`` for multiclass
 * \param fold_ids Optional fold assignments of length ``nrow`` (nullable for LOO fallback)
 * \param max_interactions Maximum pairwise numeric interactions to retain (>= 0)
 * \param max_groupby_pairs Maximum group-by pairs to retain (>= 0)
 * \param groupby_prior Positive empirical-Bayes shrinkage prior (> 0)
 * \param min_interaction_gain Minimum signal gain above stronger constituent feature (>= 0)
 * \param max_freq_cols Maximum categorical / low-card integer frequency-encoding columns (>= 0)
 * \param enable_row_stats Row-summary mode: 0 = off, 1 = binary-indicator + standardized numeric summaries, 2 = standardized numeric summaries only
 * \param enable_low_card_int_groupby Non-zero to expose low-card discrete integers (3..32) as group-by keys
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param out_dtype Output buffer dtype (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param copy_orig Non-zero to copy raw input columns into the leading columns of ``out_buf``
 * \param out_buf Optional pre-allocated row-major output buffer (nullable)
 * \param out_buf_len Capacity of ``out_buf`` in elements when non-null
 * \param[out] out_num_cols Actual output column count written per row (nullable)
 * \param[out] out_pool Output handle to newly allocated ``FeaturePoolHandle`` (NULL if 0 features selected)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolFitTransformV3(const void* data,
                                                   int data_type,
                                                   int64_t nrow,
                                                   int32_t ncol,
                                                   int is_row_major,
                                                   const int32_t* num_cols,
                                                   int32_t num_num_cols,
                                                   const int32_t* cat_cols,
                                                   int32_t num_cat_cols,
                                                   const double* y,
                                                   int32_t num_classes,
                                                   const uint8_t* fold_ids,
                                                   int32_t max_interactions,
                                                   int32_t max_groupby_pairs,
                                                   double groupby_prior,
                                                   double min_interaction_gain,
                                                   int32_t max_freq_cols,
                                                   int enable_row_stats,
                                                   int enable_low_card_int_groupby,
                                                   int num_threads,
                                                   int out_dtype,
                                                   int copy_orig,
                                                   void* out_buf,
                                                   int64_t out_buf_len,
                                                   int32_t* out_num_cols,
                                                   FeaturePoolHandle* out_pool);

/*!
 * \brief Query extended v3 metadata of a ``FeaturePoolHandle``.
 * \param pool_handle Fitted pool handle
 * \param[out] out_num_input_features Number of input columns expected (nullable)
 * \param[out] out_num_generated_features Total generated features appended (nullable)
 * \param[out] out_num_interactions Number of pairwise interaction features (nullable)
 * \param[out] out_num_groupby Number of group-by specs (nullable)
 * \param[out] out_num_freq Number of frequency-encoding features (nullable)
 * \param[out] out_num_row_stats Number of row-wise statistical summary features (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolGetInfoV3(FeaturePoolHandle pool_handle,
                                              int32_t* out_num_input_features,
                                              int32_t* out_num_generated_features,
                                              int32_t* out_num_interactions,
                                              int32_t* out_num_groupby,
                                              int32_t* out_num_freq,
                                              int32_t* out_num_row_stats);

/*!
 * \brief Fit a native EmbeddedFeaturePool v4 (adds per-column minimum cardinality filtering for
 *        frequency encoding and unsupervised TF-IDF row-L2-normalized sparse Truncated SVD over
 *        missingness + binary + top-frequency categorical one-hot indicators) and optionally transform ``data``.
 *
 * \param data Pointer to dense input matrix (float32 or float64)
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows (> 0)
 * \param ncol Number of input columns (> 0)
 * \param is_row_major Non-zero if row-major, 0 if column-major
 * \param num_cols Array of numeric column indices (nullable when ``num_num_cols == 0``)
 * \param num_num_cols Length of ``num_cols`` (>= 0)
 * \param cat_cols Array of categorical column indices (nullable when ``num_cat_cols == 0``)
 * \param num_cat_cols Length of ``cat_cols`` (>= 0)
 * \param y Target vector of length ``nrow`` (nullable for unsupervised-only pools)
 * \param num_classes Number of classes (1 for regression/binary, ``2..1024`` for multiclass)
 * \param fold_ids Optional uint8 fold IDs of length ``nrow`` for fold-clean OOF statistics (nullable)
 * \param max_interactions Maximum pairwise numeric interactions to retain (>= 0)
 * \param max_groupby_pairs Maximum group-by pairs to retain (>= 0)
 * \param groupby_prior Positive empirical-Bayes shrinkage prior (> 0)
 * \param min_interaction_gain Minimum signal gain above stronger constituent feature (>= 0)
 * \param max_freq_cols Maximum frequency-encoding columns (>= 0)
 * \param min_freq_cardinality Minimum distinct-value cardinality per frequency-encoded column (>= 2)
 * \param enable_row_stats Row-summary mode: 0 = off, 1 = binary-IDF + continuous z-score, 2 = continuous z-score only
 * \param enable_low_card_int_groupby Non-zero to expose low-card discrete integers (3..32) as group-by keys
 * \param svd_rank Target sparse Truncated SVD rank (0 = off, ``1..32``)
 * \param svd_max_terms Maximum sparse indicator vocabulary size (0 uses default 4096)
 * \param svd_seed Deterministic SplitMix64 seed for randomized SVD sketch
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param out_dtype Output buffer dtype (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param copy_orig Non-zero to copy raw input columns into the leading columns of ``out_buf``
 * \param out_buf Optional pre-allocated row-major output buffer (nullable)
 * \param out_buf_len Capacity of ``out_buf`` in elements when non-null
 * \param[out] out_num_cols Actual output column count written per row (nullable)
 * \param[out] out_pool Output handle to newly allocated ``FeaturePoolHandle`` (NULL if 0 features selected)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolFitTransformV4(const void* data,
                                                   int data_type,
                                                   int64_t nrow,
                                                   int32_t ncol,
                                                   int is_row_major,
                                                   const int32_t* num_cols,
                                                   int32_t num_num_cols,
                                                   const int32_t* cat_cols,
                                                   int32_t num_cat_cols,
                                                   const double* y,
                                                   int32_t num_classes,
                                                   const uint8_t* fold_ids,
                                                   int32_t max_interactions,
                                                   int32_t max_groupby_pairs,
                                                   double groupby_prior,
                                                   double min_interaction_gain,
                                                   int32_t max_freq_cols,
                                                   int32_t min_freq_cardinality,
                                                   int enable_row_stats,
                                                   int enable_low_card_int_groupby,
                                                   int32_t svd_rank,
                                                   int32_t svd_max_terms,
                                                   uint64_t svd_seed,
                                                   int num_threads,
                                                   int out_dtype,
                                                   int copy_orig,
                                                   void* out_buf,
                                                   int64_t out_buf_len,
                                                   int32_t* out_num_cols,
                                                   FeaturePoolHandle* out_pool);

/*!
 * \brief Fit a native v4 ``FeaturePool`` with explicit CPU/CUDA execution control.
 *
 * Identical to ``FLC_FeaturePoolFitTransformV4`` with additional ``use_cuda`` and ``gpu_device_id``
 * parameters. When ``use_cuda != 0``, executes interaction/group-by screening, group-by & frequency
 * table builds, row-wise summary fitting, and training matrix materialization natively on CUDA
 * (subsample preparation and optional sparse Truncated SVD decomposition run on CPU).
 * \param data Input dense feature matrix pointer (float32 or float64)
 * \param data_type Input matrix dtype (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param nrow Number of rows (> 0)
 * \param ncol Number of columns (> 0)
 * \param is_row_major Non-zero if ``data`` is C-contiguous row-major, 0 if column-major
 * \param num_cols Array of numeric column indices (nullable when ``num_num_cols == 0``)
 * \param num_num_cols Number of numeric column indices (>= 0)
 * \param cat_cols Array of categorical column indices (nullable when ``num_cat_cols == 0``)
 * \param num_cat_cols Number of categorical column indices (>= 0)
 * \param y Optional target array of length ``nrow`` (nullable for unsupervised mode)
 * \param num_classes 1 for scalar binary/regression, or ``2..1024`` for multiclass targets
 * \param fold_ids Optional ``uint8_t`` fold IDs of length ``nrow`` for fold-clean OOF fitting (nullable)
 * \param max_interactions Maximum pairwise numeric interaction features (>= 0)
 * \param max_groupby_pairs Maximum group-by aggregation pairs (>= 0)
 * \param groupby_prior Positive empirical-Bayes shrinkage prior (> 0)
 * \param min_interaction_gain Minimum signal gain above stronger constituent feature (>= 0)
 * \param max_freq_cols Maximum frequency-encoding columns (>= 0)
 * \param min_freq_cardinality Minimum distinct-value cardinality per frequency-encoded column (>= 2)
 * \param enable_row_stats Row-summary mode: 0 = off, 1 = binary-IDF + continuous z-score, 2 = continuous z-score only
 * \param enable_low_card_int_groupby Non-zero to expose low-card discrete integers (3..32) as group-by keys
 * \param svd_rank Target sparse Truncated SVD rank (0 = off, ``1..32``)
 * \param svd_max_terms Maximum sparse indicator vocabulary size (0 uses default 4096)
 * \param svd_seed Deterministic SplitMix64 seed for randomized SVD sketch
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param use_cuda Non-zero to run native CUDA FeaturePool fit, 0 for CPU
 * \param gpu_device_id CUDA device ordinal (>= 0) when ``use_cuda != 0``
 * \param out_dtype Output buffer dtype (``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``)
 * \param copy_orig Non-zero to copy raw input columns into the leading columns of ``out_buf``
 * \param out_buf Optional pre-allocated row-major output buffer (nullable)
 * \param out_buf_len Capacity of ``out_buf`` in elements when non-null
 * \param[out] out_num_cols Actual output column count written per row (nullable)
 * \param[out] out_pool Output handle to newly allocated ``FeaturePoolHandle`` (NULL if 0 features selected)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolFitTransformEx(const void* data,
                                                   int data_type,
                                                   int64_t nrow,
                                                   int32_t ncol,
                                                   int is_row_major,
                                                   const int32_t* num_cols,
                                                   int32_t num_num_cols,
                                                   const int32_t* cat_cols,
                                                   int32_t num_cat_cols,
                                                   const double* y,
                                                   int32_t num_classes,
                                                   const uint8_t* fold_ids,
                                                   int32_t max_interactions,
                                                   int32_t max_groupby_pairs,
                                                   double groupby_prior,
                                                   double min_interaction_gain,
                                                   int32_t max_freq_cols,
                                                   int32_t min_freq_cardinality,
                                                   int enable_row_stats,
                                                   int enable_low_card_int_groupby,
                                                   int32_t svd_rank,
                                                   int32_t svd_max_terms,
                                                   uint64_t svd_seed,
                                                   int num_threads,
                                                   int use_cuda,
                                                   int gpu_device_id,
                                                   int out_dtype,
                                                   int copy_orig,
                                                   void* out_buf,
                                                   int64_t out_buf_len,
                                                   int32_t* out_num_cols,
                                                   FeaturePoolHandle* out_pool);

/*!
 * \brief Query extended v4 metadata of a ``FeaturePoolHandle`` (including sparse SVD rank).
 * \param pool_handle Fitted pool handle
 * \param[out] out_num_input_features Number of input columns expected (nullable)
 * \param[out] out_num_generated_features Total generated features appended (nullable)
 * \param[out] out_num_interactions Number of pairwise interaction features (nullable)
 * \param[out] out_num_groupby Number of group-by specs (nullable)
 * \param[out] out_num_freq Number of frequency-encoding features (nullable)
 * \param[out] out_num_row_stats Number of row-wise statistical summary features (nullable)
 * \param[out] out_svd_rank Number of sparse Truncated SVD components (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolGetInfoV4(FeaturePoolHandle pool_handle,
                                              int32_t* out_num_input_features,
                                              int32_t* out_num_generated_features,
                                              int32_t* out_num_interactions,
                                              int32_t* out_num_groupby,
                                              int32_t* out_num_freq,
                                              int32_t* out_num_row_stats,
                                              int32_t* out_svd_rank);

/*!
 * \brief Auto-detect and/or parse a column of UTF-8 datetime strings into 6 numeric calendar features natively in C++.
 *
 * Extracts ``[epoch_days, year, month, day, day_of_week, day_of_year]`` per row (writing NaN for missing,
 * unparsable, or out-of-range years outside ``[1900, 2150]``). Supported formats: 1 = ``YYYY-MM-DD``/``YYYY/MM/DD``,
 * 2 = ``DD-MM-YYYY``/``DD/MM/YYYY``, 3 = ``MM-DD-YYYY``/``MM/DD/YYYY`` (with optional ``HH:MM[:SS[.fff]]`` and
 * ``Z``/``±HH:MM``/``±HHMM`` timezone offset converted to UTC in ``epoch_days``). When auto-detecting ambiguous
 * ``DD-MM`` vs ``MM-DD`` dates where both parse equally well, day-first (format 2) is chosen.
 * \param strings Array of ``n_rows`` NUL-terminated UTF-8 C strings (entries may be NULL or empty)
 * \param n_rows Number of rows (>= 0)
 * \param format_hint 0 to auto-detect, or fixed format ID in ``{1, 2, 3}``
 * \param[out] out_detected_format Detected (or echoed) format ID (0 if auto-detect determined non-datetime)
 * \param[out] out_features Pre-allocated row-major buffer of length >= ``6 * n_rows`` (nullable to probe format only)
 * \param out_len Capacity of ``out_features`` in ``double`` elements
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ParseDatetimeStrings(const char* const* strings,
                                              int64_t n_rows,
                                              int32_t format_hint,
                                              int32_t* out_detected_format,
                                              double* out_features,
                                              int64_t out_len);

/*!
 * \brief Free a ``FeaturePoolHandle`` returned by ``FLC_FeaturePoolFitTransform``,
 * ``FLC_FeaturePoolFitTransformV3``, or ``FLC_FeaturePoolFromString``.
 * \param pool_handle Pool handle to free (NULL is a no-op)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolFree(FeaturePoolHandle pool_handle);

/*!
 * \brief Attach (or clear when ``pool_handle`` is NULL) an embedded FeaturePool on a Booster.
 *
 * When composing pools, attach in reverse execution order: ObliquePool -> FeaturePool -> CatCTRPool.
 *
 * \param handle Booster handle
 * \param pool_handle Fitted ``FeaturePoolHandle`` to attach, or NULL to detach
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterSetFeaturePool(BoosterHandle handle,
                                               FeaturePoolHandle pool_handle);

/*!
 * \brief Query whether a Booster has an embedded FeaturePool.
 * \param handle Booster handle
 * \param[out] out_has_pool Set to 1 if attached, else 0 (nullable)
 * \param[out] out_num_input_features Set to input feature count when attached, else 0 (nullable)
 * \param[out] out_num_generated_features Set to generated feature count when attached, else 0 (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterHasFeaturePool(BoosterHandle handle,
                                               int* out_has_pool,
                                               int32_t* out_num_input_features,
                                               int32_t* out_num_generated_features);

/*!
 * \brief Serialize a ``FeaturePoolHandle`` to a UTF-8 text string.
 * \param pool_handle Fitted pool handle
 * \param buffer_len Length of ``out_str`` buffer in bytes (0 to query required size)
 * \param[out] out_len Required buffer length in bytes (including NUL terminator)
 * \param[out] out_str Output buffer of length ``buffer_len`` (nullable when ``buffer_len == 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolToString(FeaturePoolHandle pool_handle,
                                             int64_t buffer_len,
                                             int64_t* out_len,
                                             char* out_str);

/*!
 * \brief Deserialize a ``FeaturePoolHandle`` from UTF-8 text produced by ``FLC_FeaturePoolToString``.
 * \param pool_str NUL-terminated UTF-8 string containing a ``feature_pool:`` section
 * \param[out] out_pool Output handle to newly allocated ``FeaturePoolHandle``; free with ``FLC_FeaturePoolFree``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FeaturePoolFromString(const char* pool_str,
                                               FeaturePoolHandle* out_pool);

/*!
 * \brief Detect exact Tomek links (mutual opposite-class 1-NN pairs) on GPU or CPU.
 *
 * Writes a uint8_t ``row_mult`` keep vector ``out_keep_mult[0..num_rows-1]`` where
 * 1 = keep row and 0 = removed Tomek link, ready to pass to ``FLC_BoosterSetRowMult``.
 *
 * \param X Row-major float32 feature matrix (``num_rows * num_features``)
 * \param y Float32 binary labels (``num_rows``; values > 0.5 are positive)
 * \param num_rows Number of rows
 * \param num_features Number of features (> 0)
 * \param standardize Non-zero to z-score each feature (ignoring non-finite entries)
 * \param remove_mode 0 = remove majority endpoint only; 1 = remove both endpoints
 * \param device_type 0 = auto (CUDA or Metal if available, else CPU), 1 = CPU, 2 = CUDA, 3 = Metal
 * \param[out] out_keep_mult Output uint8_t buffer of length ``num_rows`` (1 = keep, 0 = remove)
 * \param[out] out_num_links Optional output count of detected Tomek link pairs
 * \param[out] out_elapsed_ms Optional output wall-clock time in milliseconds
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FindTomekLinks(const float* X,
                                        const float* y,
                                        int32_t num_rows,
                                        int32_t num_features,
                                        int standardize,
                                        int remove_mode,
                                        int device_type,
                                        uint8_t* out_keep_mult,
                                        int32_t* out_num_links,
                                        double* out_elapsed_ms);

/*!
 * \brief Single-pass Tomek Links detector on GPU or CPU with cross-fold exemption tracking.
 *
 * Identical to ``FLC_FindTomekLinks``, plus when ``fold_ids`` and ``out_exempt_fold`` are non-NULL,
 * records the partner's fold in ``out_exempt_fold[q]`` for cross-fold dropped rows (255 = none) so
 * CV members never suffer held-out-label-driven removals (note: does not re-run 1-NN per fold).
 */
FALCATA_C_EXPORT int FLC_FindTomekLinksCV(const float* X,
                                          const float* y,
                                          const uint8_t* fold_ids,
                                          int32_t num_rows,
                                          int32_t num_features,
                                          int standardize,
                                          int remove_mode,
                                          int device_type,
                                          uint8_t* out_keep_mult,
                                          uint8_t* out_exempt_fold,
                                          int32_t* out_num_links,
                                          double* out_elapsed_ms);

/*!
 * \brief Generate a unified uint8_t ``row_mult[0..num_data-1]`` vector using Falcata's
 *        stateless Philox4x32-10 generators (exact CPU/CUDA parity for all policies except
 *        normal-approximation stochastic ROS with target multiplier > 21, which uses the same
 *        Philox stream subject to single-precision transcendental rounding).
 *
 * \param policy 0 = all ones, 1 = subsample (param = fraction), 2 = bootstrap Poisson(1),
 *               3 = fold mask (uses ``fold_ids`` & ``holdout_fold``),
 *               4 = balanced RUS (uses ``labels`` & ``param`` = target min:maj ratio),
 *               5 = balanced ROS (uses ``labels``, ``param`` = target min:maj ratio, ``stochastic``)
 * \param num_data Number of rows
 * \param labels Optional float32 binary labels (required for policies 4 and 5)
 * \param fold_ids Optional uint8_t fold assignments (required for policy 3)
 * \param holdout_fold Fold ID to exclude (for policy 3)
 * \param param Policy parameter (fraction for policy 1, ratio for policies 4 and 5; for 4 and 5 a value <= 0
 *              selects the adaptive auto ratio ``min(0.5, max(0.05, 5 * minority_rate))``)
 * \param stochastic Non-zero for stochastic Poisson ROS (policy 5), 0 for deterministic floor/ceil
 * \param seed RNG seed
 * \param stream_id Stream/member index for independent draws
 * \param device_type 0 = auto (CPU), 1 = CPU, 2 = CUDA, 3 = Apple Metal
 * \param[out] out_row_mult Output uint8_t buffer of length ``num_data``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BuildRowMult(int32_t policy,
                                      int32_t num_data,
                                      const float* labels,
                                      const uint8_t* fold_ids,
                                      uint8_t holdout_fold,
                                      double param,
                                      int stochastic,
                                      uint32_t seed,
                                      uint32_t stream_id,
                                      int device_type,
                                      uint8_t* out_row_mult);

#if !defined(__cplusplus) && (!defined(__STDC__) || (__STDC_VERSION__ < 199901L))
/*! \brief Inline specifier no-op in C using standards before C99. */
#define INLINE_FUNCTION
#else
/*! \brief Inline specifier. */
#define INLINE_FUNCTION inline
#endif

#if !defined(__cplusplus) && (!defined(__STDC__) || (__STDC_VERSION__ < 201112L))
/*! \brief Thread local specifier no-op in C using standards before C11. */
#define THREAD_LOCAL
#elif !defined(__cplusplus)
/*! \brief Thread local specifier. */
#define THREAD_LOCAL _Thread_local
#elif defined(_MSC_VER)
/*! \brief Thread local specifier. */
#define THREAD_LOCAL __declspec(thread)
#else
/*! \brief Thread local specifier. */
#define THREAD_LOCAL thread_local
#endif

/*!
 * \brief Set string message of the last error, as returned by ``FLC_GetLastError`` on the same thread.
 * \note
 * The message is kept per thread and truncated to 511 characters.
 * \param msg Error message
 */
FALCATA_C_EXPORT void FLC_SetLastError(const char* msg);

/* ===== Model Compression APIs ===== */

/*! \brief Handle of an Algebraic Decision Diagram (ADD) compressed model. */
typedef void* AddModelHandle;
/*! \brief Handle of a QuickScorer / v-QuickScorer / RapidScorer compressed model. */
typedef void* QuickScorerHandle;
/*! \brief Handle of a Forest Inference Library (FIL) GPU compiled model. */
typedef void* FilModelHandle;
/*! \brief Handle of a Hummingbird-style Tensor/GEMM compiled model. */
typedef void* TensorModelHandle;
/*! \brief Handle of an AOT-compiled native C or LLVM IR inference model. */
typedef void* CompiledNativeHandle;
/*! \brief Handle of an automatic optimal/dynamic compressed inference model. */
typedef void* AutoModelHandle;

/*! \brief Compress a booster using the unified C++ optimal/dynamic planner. */
FALCATA_C_EXPORT int FLC_CompressAuto(BoosterHandle handle,
                                      int mode,
                                      int goal,
                                      int device_policy,
                                      int sign_only,
                                      int target_threads,
                                      int allow_aot,
                                      int hybrid_leaf_cutoff,
                                      int gpu_backend,
                                      int eager_gpu,
                                      double time_budget_s,
                                      double parity_atol,
                                      const float* cal_data,
                                      int64_t cal_rows,
                                      int32_t cal_cols,
                                      AutoModelHandle* out_auto,
                                      double* out_compress_time_s);

/*! \brief Free an auto-compressed model handle. */
FALCATA_C_EXPORT int FLC_AutoFree(AutoModelHandle handle);

/*! \brief Run batch float32 prediction with an auto-compressed model. */
FALCATA_C_EXPORT int FLC_AutoPredictFloat32(AutoModelHandle handle,
                                            const float* data,
                                            int64_t num_rows,
                                            int32_t num_cols,
                                            int raw_score,
                                            int num_threads,
                                            int device_override,
                                            int data_on_device,
                                            int* out_used_device,
                                            int64_t* out_len,
                                            double* out);

/*! \brief Run batch float64 prediction with an auto-compressed model. */
FALCATA_C_EXPORT int FLC_AutoPredictFloat64(AutoModelHandle handle,
                                            const double* data,
                                            int64_t num_rows,
                                            int32_t num_cols,
                                            int raw_score,
                                            int num_threads,
                                            int device_override,
                                            int data_on_device,
                                            int* out_used_device,
                                            int64_t* out_len,
                                            double* out);

/*! \brief Export the auto-compressed model plan as a heap-allocated JSON string. */
FALCATA_C_EXPORT int FLC_AutoGetPlanJsonOwned(AutoModelHandle handle,
                                              int64_t* out_len,
                                              char** out_buf);

/*! \brief Retrieve a cloned BoosterHandle from an auto-compressed model. */
FALCATA_C_EXPORT int FLC_AutoGetBooster(AutoModelHandle handle,
                                        BoosterHandle* out_booster);

/*! \brief Serialize an auto-compressed model into an owned FLCAUTO1 binary buffer. */
FALCATA_C_EXPORT int FLC_AutoSerializeOwned(AutoModelHandle handle,
                                            int64_t* out_len,
                                            char** out_buf);

/*! \brief Deserialize an FLCAUTO1 binary buffer into an AutoModelHandle. */
FALCATA_C_EXPORT int FLC_AutoDeserialize(const char* data,
                                         int64_t len,
                                         int eager_gpu,
                                         AutoModelHandle* out_auto);

/*! \brief Inspect structural statistics of a booster's trees. */
FALCATA_C_EXPORT int FLC_BoosterInspectStructure(BoosterHandle handle,
                                                 int64_t* out_summary,
                                                 int32_t* out_per_tree_leaves,
                                                 int32_t max_trees);

/*! \brief Extract a subset of trees from a booster into a new BoosterHandle. */
FALCATA_C_EXPORT int FLC_BoosterExtractTreeSubset(BoosterHandle handle,
                                                  const int32_t* tree_indices,
                                                  int32_t num_indices,
                                                  int average_output,
                                                  BoosterHandle* out_booster);

/*! \brief Apply the booster's objective output conversion to raw margin scores. */
FALCATA_C_EXPORT int FLC_BoosterConvertRawScores(BoosterHandle handle,
                                                 const double* raw_scores,
                                                 int64_t nrow,
                                                 int64_t num_iteration,
                                                 int num_threads,
                                                 double* out_scores);

/*! \brief Compress a booster into a Born-Again single decision tree. */
FALCATA_C_EXPORT int FLC_CompressBornAgain(BoosterHandle handle,
                                           int mode,
                                           int objective,
                                           double decision_threshold,
                                           double tolerance,
                                           int64_t max_dp_states,
                                           int64_t max_leaves,
                                           double time_limit_s,
                                           int fallback_to_heuristic,
                                           int post_prune,
                                           BoosterHandle* out_booster,
                                           int64_t* out_stats_i64,
                                           double* out_compress_time_s);

/*! \brief Compress a booster into an Algebraic Decision Diagram (ADD). */
FALCATA_C_EXPORT int FLC_CompressAdd(BoosterHandle handle,
                                     int mode,
                                     int var_order,
                                     double decision_threshold,
                                     double leaf_precision,
                                     int64_t max_nodes,
                                     int eliminate_infeasible,
                                     AddModelHandle* out_add,
                                     int64_t* out_stats_i64,
                                     double* out_compress_time_s);

/*! \brief Free an ADD model handle. */
FALCATA_C_EXPORT int FLC_AddFree(AddModelHandle handle);

/*! \brief Run batch float32 prediction on an ADD model. */
FALCATA_C_EXPORT int FLC_AddPredictFloat32(AddModelHandle handle,
                                           const float* data,
                                           int64_t num_rows,
                                           int num_cols,
                                           int raw_score,
                                           int num_threads,
                                           double* out);

/*! \brief Run batch float64 prediction on an ADD model. */
FALCATA_C_EXPORT int FLC_AddPredictFloat64(AddModelHandle handle,
                                           const double* data,
                                           int64_t num_rows,
                                           int num_cols,
                                           int raw_score,
                                           int num_threads,
                                           double* out);

/*! \brief Serialize an ADD model into an owned binary buffer. */
FALCATA_C_EXPORT int FLC_AddSerializeOwned(AddModelHandle handle,
                                           int64_t* out_len,
                                           char** out_buf);

/*! \brief Deserialize an ADD model from a binary buffer. */
FALCATA_C_EXPORT int FLC_AddDeserialize(const char* data,
                                        int64_t len,
                                        AddModelHandle* out_add);

/*!
 * \brief Compile a booster into a QuickScorer / v-QuickScorer / RapidScorer model.
 * \param handle Source Booster handle.
 * \param variant Variant selector (`0` = QuickScorer, `1` = v-QuickScorer, `2` = RapidScorer).
 * \param block_size Trees per bitvector block (`<= 0` selects an adaptive L2-friendly block size;
 *        any positive value is honored explicitly).
 * \param[out] out_qs Created QuickScorer model handle.
 * \param[out] out_stats_i64 Optional 13-element summary stats array (may be NULL).
 * \param[out] out_compress_time_s Optional compression duration in seconds (may be NULL).
 * \return 0 when succeed, -1 when failure happens.
 */
FALCATA_C_EXPORT int FLC_CompressQuickScorer(BoosterHandle handle,
                                             int variant,
                                             int block_size,
                                             QuickScorerHandle* out_qs,
                                             int64_t* out_stats_i64,
                                             double* out_compress_time_s);

/*! \brief Free a QuickScorer model handle. */
FALCATA_C_EXPORT int FLC_QuickScorerFree(QuickScorerHandle handle);

/*! \brief Run batch float32 prediction on a QuickScorer model. */
FALCATA_C_EXPORT int FLC_QuickScorerPredictFloat32(QuickScorerHandle handle,
                                                   const float* data,
                                                   int64_t num_rows,
                                                   int num_cols,
                                                   int raw_score,
                                                   int num_threads,
                                                   double* out);

/*! \brief Run batch float64 prediction on a QuickScorer model. */
FALCATA_C_EXPORT int FLC_QuickScorerPredictFloat64(QuickScorerHandle handle,
                                                   const double* data,
                                                   int64_t num_rows,
                                                   int num_cols,
                                                   int raw_score,
                                                   int num_threads,
                                                   double* out);

/*! \brief Emit standalone Treelite-style C source code for a booster. */
FALCATA_C_EXPORT int FLC_CompilerEmitCSourceOwned(BoosterHandle handle,
                                                  int64_t* out_len,
                                                  char** out_buf,
                                                  int64_t* out_stats_i64,
                                                  double* out_emit_time_s);

/*! \brief Emit LLVM IR source code for a booster. */
FALCATA_C_EXPORT int FLC_CompilerEmitLlvmIrOwned(BoosterHandle handle,
                                                 int64_t* out_len,
                                                 char** out_buf,
                                                 int64_t* out_stats_i64,
                                                 double* out_emit_time_s);

/*! \brief Execute an LLVM JIT-compiled range prediction function across OpenMP threads. */
FALCATA_C_EXPORT int FLC_CompilerRunLlvmRangeParallel(void* fn_ptr,
                                                      const float* data,
                                                      int64_t num_rows,
                                                      int num_cols,
                                                      int raw_score,
                                                      int num_threads,
                                                      double* out);

/*! \brief Extract Hummingbird-style tensor/GEMM tables for a booster. */
FALCATA_C_EXPORT int FLC_CompilerExtractHummingbirdOwned(BoosterHandle handle,
                                                         int max_leaves_per_block,
                                                         int64_t* out_len,
                                                         char** out_buf,
                                                         int64_t* out_stats_i64,
                                                         double* out_emit_time_s);

/*!
 * \brief Compile a booster into a native C++ Hummingbird-style Tensor/GEMM model.
 *
 * \param handle Booster handle
 * \param max_leaves_per_block Maximum leaves packed per tensor block (<= 0 uses default 1024)
 * \param batch_size Row tile size used during inference (<= 0 uses default 4096)
 * \param[out] out_model Receives newly allocated TensorModelHandle (free with ``FLC_TensorModelFree``)
 * \param[out] out_stats_i64 Optional length-7 array: ``[trees, nodes, leaves, max_depth, num_features, num_blocks, matrix_bytes]``
 * \param[out] out_compress_time_s Optional compile time in seconds
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CompileTensorModel(BoosterHandle handle,
                                            int max_leaves_per_block,
                                            int batch_size,
                                            TensorModelHandle* out_model,
                                            int64_t* out_stats_i64,
                                            double* out_compress_time_s);

/*! \brief Free a Hummingbird Tensor/GEMM compiled model handle. */
FALCATA_C_EXPORT int FLC_TensorModelFree(TensorModelHandle handle);

/*!
 * \brief Run batch float32 prediction on a native Tensor/GEMM model.
 *
 * \param handle TensorModelHandle created by ``FLC_CompileTensorModel`` or ``FLC_TensorModelDeserialize``
 * \param data Row-major ``num_rows x num_cols`` float32 feature matrix
 * \param num_rows Number of rows (>= 0)
 * \param num_cols Number of columns (>= model ``num_features``)
 * \param raw_score Non-zero to return raw margins, 0 to apply objective transform
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param[out] out Pre-allocated length-``num_rows`` float64 output array
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_TensorModelPredictFloat32(TensorModelHandle handle,
                                                   const float* data,
                                                   int64_t num_rows,
                                                   int num_cols,
                                                   int raw_score,
                                                   int num_threads,
                                                   double* out);

/*!
 * \brief Serialize a native Tensor/GEMM model into an owned binary buffer (free with ``FLC_FreeOwnedBuffer``).
 *
 * \param handle TensorModelHandle
 * \param[out] out_len Byte length of the serialized buffer
 * \param[out] out_buf Receives newly allocated buffer (free with ``FLC_FreeOwnedBuffer``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_TensorModelSerializeOwned(TensorModelHandle handle,
                                                   int64_t* out_len,
                                                   char** out_buf);

/*!
 * \brief Deserialize a binary Tensor/GEMM model buffer created by ``FLC_TensorModelSerializeOwned``.
 *
 * \param data Serialized binary buffer
 * \param len Byte length of ``data``
 * \param batch_size Row tile size used during inference (<= 0 uses default 4096)
 * \param[out] out_model Receives newly allocated TensorModelHandle (free with ``FLC_TensorModelFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_TensorModelDeserialize(const char* data,
                                                int64_t len,
                                                int batch_size,
                                                TensorModelHandle* out_model);

/*!
 * \brief Compile a booster into a native shared library via C (Treelite) or LLVM IR (lleaves) and load it.
 *
 * \param handle Booster handle
 * \param backend_kind ``0`` for C (gcc/clang/cc), ``1`` for LLVM IR (clang)
 * \param opt_level Optimization level in ``[0, 3]``
 * \param compiler_override Optional explicit compiler binary name/path (NULL or empty auto-detects on PATH)
 * \param[out] out_model Receives newly allocated CompiledNativeHandle (free with ``FLC_CompiledNativeFree``)
 * \param[out] out_stats_i64 Optional length-7 array: ``[trees, nodes, leaves, max_depth, num_features, source_bytes, so_bytes]``
 * \param[out] out_times_f64 Optional length-3 array: ``[emit_time_s, compile_time_s, total_time_s]``
 * \param[out] out_compiler_used Optional buffer receiving the resolved compiler path (NUL-terminated)
 * \param out_compiler_used_cap Capacity of ``out_compiler_used`` in bytes (0 to skip)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CompileNativeModel(BoosterHandle handle,
                                            int backend_kind,
                                            int opt_level,
                                            const char* compiler_override,
                                            CompiledNativeHandle* out_model,
                                            int64_t* out_stats_i64,
                                            double* out_times_f64,
                                            char* out_compiler_used,
                                            int64_t out_compiler_used_cap);

/*! \brief Free an AOT-compiled native C/LLVM model handle and delete its temporary artifacts. */
FALCATA_C_EXPORT int FLC_CompiledNativeFree(CompiledNativeHandle handle);

/*!
 * \brief Run batch float32 prediction on an AOT-compiled native C/LLVM model.
 *
 * \param handle CompiledNativeHandle created by ``FLC_CompileNativeModel``
 * \param data Row-major ``num_rows x num_cols`` float32 feature matrix
 * \param num_rows Number of rows (>= 0)
 * \param num_cols Number of columns (>= model ``num_features``)
 * \param raw_score Non-zero to return raw margins, 0 to apply objective transform
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param[out] out Pre-allocated length-``num_rows`` float64 output array
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CompiledNativePredictFloat32(CompiledNativeHandle handle,
                                                      const float* data,
                                                      int64_t num_rows,
                                                      int num_cols,
                                                      int raw_score,
                                                      int num_threads,
                                                      double* out);

/*! \brief Compile a booster into a CUDA FIL GPU inference model. */
FALCATA_C_EXPORT int FLC_CompileFilGpu(BoosterHandle handle,
                                       FilModelHandle* out_fil,
                                       int64_t* out_stats_i64,
                                       double* out_compress_time_s);

/*! \brief Free a FIL GPU model handle. */
FALCATA_C_EXPORT int FLC_FilGpuFree(FilModelHandle handle);

/*! \brief Run batch float32 prediction on a FIL GPU model. */
FALCATA_C_EXPORT int FLC_FilGpuPredictFloat32(FilModelHandle handle,
                                              const float* data,
                                              int64_t num_rows,
                                              int num_cols,
                                              int raw_score,
                                              double* out);

/*! \brief Benchmark device-resident kernel latency on a FIL GPU model. */
FALCATA_C_EXPORT int FLC_FilGpuBenchmarkDeviceMs(FilModelHandle handle,
                                                 const float* data,
                                                 int64_t num_rows,
                                                 int num_cols,
                                                 int raw_score,
                                                 int repeats,
                                                 double* out,
                                                 double* out_kernel_ms);

/*! \brief Encode a booster using Painsky & Rosset lossless entropy coding. */
FALCATA_C_EXPORT int FLC_CompressLosslessEncodingOwned(BoosterHandle handle,
                                                       int use_interval_narrowing,
                                                       int use_depth_conditioning,
                                                       int64_t* out_len,
                                                       char** out_buf,
                                                       int64_t* out_stats_i64,
                                                       double* out_compress_time_s);

/*! \brief Decode a lossless entropy-encoded booster buffer back into a BoosterHandle. */
FALCATA_C_EXPORT int FLC_DecompressLosslessEncoding(const char* data,
                                                    int64_t len,
                                                    BoosterHandle* out_booster,
                                                    double* out_decompress_time_s);

/*!
 * \brief Feature importances of many regression targets that share one feature matrix, without keeping models.
 *
 * Built for gene regulatory network inference (GRNBoost2: ``boosting=gbdt``, GENIE3: ``boosting=rf``), where each of
 * thousands of genes is regressed on the same transcription factors. Splits are exact. Parameters (``key=value``):
 * ``boosting``, ``device_type`` (cpu, cuda, metal, auto), ``num_iterations``, ``learning_rate``, ``max_depth`` (1 to 4, gbdt only; rf
 * grows to purity), ``feature_fraction_bynode``, ``bagging_fraction`` (gbdt only; rf draws bootstrap samples),
 * ``oob_early_stopping_window`` (gbdt: stop a target when the mean out-of-bag improvement of its last trees is
 * negative; 0 disables), ``seed``, ``num_threads``, ``gpu_device_id``, ``max_concurrent_targets``
 * (gbdt on cuda; 0, the default, picks 8192, or 2048 from 32768 rows on; also limited by free GPU memory),
 * ``num_repeats`` (models per target with their own random streams, trained together; importances are averaged).
 *
 * With gbdt on cuda, the up to 32 targets trained side by side in a group share their draws of candidate features. The
 * same seed therefore gives slightly different importances under another ``max_concurrent_targets``, and with fewer than
 * 32 targets, repeats of one target can share those draws (never their bags of rows).
 *
 * \param features       Row-major feature matrix (num_rows * num_features), finite values only
 * \param num_rows       Number of rows
 * \param num_features   Number of features (at most 65535)
 * \param target_values  Targets: dense column-major (num_rows * num_targets), or the values of sparse columns
 * \param target_indptr  Column pointers (num_targets + 1) of sparse targets, or null for dense ones
 * \param target_indices Row indices of sparse targets, or null for dense ones
 * \param num_targets    Number of targets
 * \param self_feature   Per target, the feature that is the target itself and must be left out (-1: none); nullable
 * \param parameters     Parameter string
 * \param[out] out_importance Row-major (num_targets * num_features). Each target's gains sum to 1 (rf) or to its number
 *                       of trees (gbdt), averaged over the repeats
 * \param[out] out_num_trees  Trees grown per target, summed over the repeats; nullable
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ManyTargetImportance(const float* features,
                                              int32_t num_rows,
                                              int32_t num_features,
                                              const float* target_values,
                                              const int64_t* target_indptr,
                                              const int32_t* target_indices,
                                              int32_t num_targets,
                                              const int32_t* self_feature,
                                              const char* parameters,
                                              float* out_importance,
                                              int32_t* out_num_trees);

/*!
 * \brief Train regression students on X from labels mixed with a cross-fitted teacher that also sees Z.
 *
 * Z holds features that exist for training rows only, possibly for a part of them. For every outer fold F and every
 * other fold K, a teacher is fitted on [X, Z] with the rows of F and of K left out, and predicts q for the rows of K.
 * The student of F is trained on X outside F with the targets ``(1 - alpha) * label + alpha * q`` (just ``label`` where
 * Z is missing), and predicts F. The teacher without F and K serves both orders of the pair, so ``nfold`` folds take
 * ``nfold * (nfold - 1) / 2`` teacher fits. The final student is trained on all rows; its teachers leave out one fold
 * each, and their labels are not used for the outer folds.
 *
 * Every model is trained on a Dataset built from its own training rows, so bin boundaries do not see held-out rows
 * either. Labels and Z of fold F therefore cannot change the predictions for F. Row weights are used as given and are
 * not changed by the availability of Z. The teachers are discarded; the returned Boosters are ordinary models of X.
 *
 * Teacher and student need ``objective=regression`` and a fixed ``num_iterations``; early stopping is refused. Each
 * trains on the ``device_type`` in its own parameters. ``categorical_feature`` of the teacher counts the columns of
 * [X, Z].
 *
 * \param x                     Dense matrix of the student's features
 * \param x_data_type           C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64
 * \param x_num_col             Number of columns of x
 * \param x_is_row_major        1 for row-major, 0 for column-major
 * \param z                     Dense matrix of the training-only features, same rows as x
 * \param z_data_type           C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64
 * \param z_num_col             Number of columns of z
 * \param z_is_row_major        1 for row-major, 0 for column-major
 * \param num_row               Number of rows
 * \param label                 Finite regression labels
 * \param weight                Row weights of teacher and student, or null
 * \param z_available           Non-zero where Z was measured, or null when it always was. Rows without Z do not train
 *                              the teacher and keep their label
 * \param fold_ids              Fold of every row (0 to nfold - 1, at least 3 folds), or null to build folds without
 *                              looking at the labels
 * \param group_ids             Group of every row, or null. A group must lie in one fold
 * \param feature_names         x_num_col names stored in the students, or null
 * \param student_parameters    Parameters of the student
 * \param teacher_parameters    Parameters of the teacher
 * \param parameters            ``alpha`` (required, in [0, 1]), ``nfold`` (5, or the folds in fold_ids) and ``seed``
 *                              (0; shuffles folds built without groups), as ``key=value`` separated by spaces
 * \param out_fold_students_len Number of handles that out_fold_students can hold, at least the number of folds
 * \param[out] out_fold_students    Student of every outer fold; free each with FLC_BoosterFree
 * \param[out] out_final_student    Student trained on all rows, or null to skip it and its teachers
 * \param[out] out_fold_ids         Fold of every row (num_row); nullable
 * \param[out] out_oof_predictions  Prediction for every row by the student of its fold (num_row); nullable
 * \param[out] out_outer_targets    Row-major training targets (folds * num_row) of the outer students, NaN for the rows
 *                                  of the outer fold; nullable
 * \param[out] out_final_targets    Training targets of the final student (num_row); nullable
 * \param[out] out_stats            Six values: folds, teacher fits, and seconds spent on building datasets, training
 *                                  teachers, training students and predicting; nullable
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CrossFitTeacherTrain(const void* x,
                                              int x_data_type,
                                              int32_t x_num_col,
                                              int x_is_row_major,
                                              const void* z,
                                              int z_data_type,
                                              int32_t z_num_col,
                                              int z_is_row_major,
                                              int32_t num_row,
                                              const float* label,
                                              const float* weight,
                                              const uint8_t* z_available,
                                              const int32_t* fold_ids,
                                              const int64_t* group_ids,
                                              const char* const* feature_names,
                                              const char* student_parameters,
                                              const char* teacher_parameters,
                                              const char* parameters,
                                              int32_t out_fold_students_len,
                                              BoosterHandle* out_fold_students,
                                              BoosterHandle* out_final_student,
                                              int32_t* out_fold_ids,
                                              double* out_oof_predictions,
                                              float* out_outer_targets,
                                              float* out_final_targets,
                                              double* out_stats);

/*!
 * \brief FLC_CrossFitTeacherTrain with additional training examples that have features but no label.
 *
 * The teacher labels the extra examples. Each belongs to the fold of its parent rows or group. The student of outer
 * fold F trains on the labeled rows outside F, followed by the extra examples outside F; those of fold K carry the
 * prediction of the teacher that was fitted without F and K. The final student trains on everything, with labels from
 * its own teachers. Extra examples never train a teacher and are never validated, predicted or scored. ``alpha`` only
 * concerns the labeled rows: with ``alpha=0`` they keep their labels, and the extra examples still get theirs.
 * Without extra examples this is FLC_CrossFitTeacherTrain.
 *
 * \param x                     Dense matrix of the student's features
 * \param x_data_type           C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64
 * \param x_num_col             Number of columns of x
 * \param x_is_row_major        1 for row-major, 0 for column-major
 * \param z                     Dense matrix of the training-only features, same rows as x
 * \param z_data_type           C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64
 * \param z_num_col             Number of columns of z
 * \param z_is_row_major        1 for row-major, 0 for column-major
 * \param num_row               Number of rows
 * \param label                 Finite regression labels
 * \param weight                Row weights of teacher and student, or null
 * \param z_available           Non-zero where Z was measured, or null when it always was. Rows without Z do not train
 *                              the teacher and keep their label
 * \param fold_ids              Fold of every row (0 to nfold - 1, at least 3 folds), or null to build folds without
 *                              looking at the labels
 * \param group_ids             Group of every row, or null. A group must lie in one fold
 * \param feature_names         x_num_col names stored in the students, or null
 * \param extra_x               Dense matrix with x_num_col columns, or null without extra examples
 * \param extra_x_data_type     C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64
 * \param extra_x_is_row_major  1 for row-major, 0 for column-major
 * \param extra_z               Dense matrix with z_num_col columns, same rows as extra_x; null without extra examples
 * \param extra_z_data_type     C_API_DTYPE_FLOAT32 or C_API_DTYPE_FLOAT64
 * \param extra_z_is_row_major  1 for row-major, 0 for column-major
 * \param num_extra             Number of extra examples; 0 for none
 * \param extra_parents         Labeled rows that each example was made from, row-major (num_extra * num_extra_parents)
 *                              with -1 for unused entries, or null. They must lie in one group and one fold
 * \param num_extra_parents     Number of parent columns
 * \param extra_group_ids       Group of each example, or null. It must be a group in group_ids. At least one of
 *                              extra_parents and extra_group_ids is needed
 * \param extra_weight          Finite weights of the examples that are not negative, or null for ones
 * \param student_parameters    Parameters of the student
 * \param teacher_parameters    Parameters of the teacher
 * \param parameters            ``alpha`` (required, in [0, 1]), ``nfold`` (5, or the folds in fold_ids) and ``seed``
 *                              (0; shuffles folds built without groups), as ``key=value`` separated by spaces
 * \param out_fold_students_len Number of handles that out_fold_students can hold, at least the number of folds
 * \param[out] out_fold_students    Student of every outer fold; free each with FLC_BoosterFree
 * \param[out] out_final_student    Student trained on all rows, or null to skip it and its teachers
 * \param[out] out_fold_ids         Fold of every row (num_row); nullable
 * \param[out] out_oof_predictions  Prediction for every row by the student of its fold (num_row); nullable
 * \param[out] out_outer_targets    Row-major training targets (folds * num_row) of the outer students, NaN for the rows
 *                                  of the outer fold; nullable
 * \param[out] out_final_targets    Training targets of the final student (num_row); nullable
 * \param[out] out_stats            Six values: folds, teacher fits, and seconds spent on building datasets, training
 *                                  teachers, training students and predicting; nullable
 * \param[out] out_extra_fold_ids       Fold of every extra example (num_extra); nullable
 * \param[out] out_outer_extra_targets  Row-major labels (folds * num_extra) of the extra examples for the outer
 *                                      students, NaN for the examples of the outer fold; nullable
 * \param[out] out_final_extra_targets  Labels of the extra examples for the final student (num_extra); nullable
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CrossFitTeacherTrainEx(const void* x,
                                                int x_data_type,
                                                int32_t x_num_col,
                                                int x_is_row_major,
                                                const void* z,
                                                int z_data_type,
                                                int32_t z_num_col,
                                                int z_is_row_major,
                                                int32_t num_row,
                                                const float* label,
                                                const float* weight,
                                                const uint8_t* z_available,
                                                const int32_t* fold_ids,
                                                const int64_t* group_ids,
                                                const char* const* feature_names,
                                                const void* extra_x,
                                                int extra_x_data_type,
                                                int extra_x_is_row_major,
                                                const void* extra_z,
                                                int extra_z_data_type,
                                                int extra_z_is_row_major,
                                                int32_t num_extra,
                                                const int32_t* extra_parents,
                                                int32_t num_extra_parents,
                                                const int64_t* extra_group_ids,
                                                const float* extra_weight,
                                                const char* student_parameters,
                                                const char* teacher_parameters,
                                                const char* parameters,
                                                int32_t out_fold_students_len,
                                                BoosterHandle* out_fold_students,
                                                BoosterHandle* out_final_student,
                                                int32_t* out_fold_ids,
                                                double* out_oof_predictions,
                                                float* out_outer_targets,
                                                float* out_final_targets,
                                                double* out_stats,
                                                int32_t* out_extra_fold_ids,
                                                float* out_outer_extra_targets,
                                                float* out_final_extra_targets);

/*! \brief Handle of a native CPU/CUDA IsolationForest model. */
typedef void* IsolationForestHandle;

/*!
 * \brief Fit an axis-aligned or sparse-oblique Isolation Forest natively on CPU or CUDA.
 *
 * Row sampling uses exact deterministic without-replacement Floyd sampling with
 * Philox4x32-10 and a full 64-bit seed. Supports up to INT32_MAX training rows.
 *
 * \param data_row_major       Row-major float32 feature matrix (nrow * ncol)
 * \param nrow                 Number of training rows (2 <= nrow <= INT32_MAX)
 * \param ncol                 Number of features (>= 1)
 * \param num_trees            Number of isolation trees (>= 1)
 * \param max_samples          Subsample size psi per tree (<= 0 defaults to 256; CUDA uses shared memory for <= 1024 and batched global workspace for > 1024)
 * \param max_depth            Maximum tree depth (<= 0 defaults to ceil(log2(psi)); max 30)
 * \param min_samples_leaf     Minimum rows required in each child leaf (>= 1)
 * \param split_axis           0 = axis_aligned, 1 = sparse_oblique
 * \param oblique_num_features Features per sparse-oblique projection (<= 0 auto; max 8)
 * \param use_cuda             Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param gpu_device_id        GPU device ordinal (>= 0) when use_cuda != 0
 * \param seed                 Deterministic 64-bit Philox4x32-10 seed
 * \param num_threads          OpenMP threads on CPU (<= 0 uses default)
 * \param out_handle           Output handle; free with FLC_IsolationForestFree
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IsolationForestFit(const float* data_row_major,
                                            int64_t nrow,
                                            int32_t ncol,
                                            int32_t num_trees,
                                            int32_t max_samples,
                                            int32_t max_depth,
                                            int32_t min_samples_leaf,
                                            int32_t split_axis,
                                            int32_t oblique_num_features,
                                            int32_t use_cuda,
                                            int32_t gpu_device_id,
                                            uint64_t seed,
                                            int32_t num_threads,
                                            IsolationForestHandle* out_handle);

/*!
 * \brief Fit a native CPU/CUDA IsolationForest with per-tree feature subsampling (``max_features``)
 *        and optional with-replacement bootstrap sampling (``bootstrap``).
 *
 * When ``max_features <= 0`` (or ``>= ncol``) and ``bootstrap == 0``, produces bit-identical trees
 * to ``FLC_IsolationForestFit``.
 *
 * \param data_row_major       Row-major float32 feature matrix of shape [nrow, ncol]
 * \param nrow                 Number of training rows (>= 2)
 * \param ncol                 Number of features (>= 1)
 * \param num_trees            Number of isolation trees (>= 1)
 * \param max_samples          Subsample size psi per tree (<= 0 defaults to 256)
 * \param max_depth            Maximum tree depth (<= 0 defaults to ceil(log2(min(nrow, max_samples))), max 30)
 * \param min_samples_leaf     Minimum number of samples per leaf (>= 1)
 * \param split_axis           0 = axis-aligned, 1 = sparse-oblique
 * \param oblique_num_features Number of features per oblique projection (<= 0 auto, max 8)
 * \param max_features         Candidate features sampled without replacement per tree (<= 0 or >= ncol = all)
 * \param bootstrap            0 = without-replacement Floyd sampling, 1 = with-replacement bootstrap sampling
 * \param use_cuda             Non-zero to fit on CUDA GPU, 0 for CPU OpenMP
 * \param gpu_device_id        CUDA device ordinal (>= 0)
 * \param seed                 64-bit Philox4x32-10 random seed
 * \param num_threads          CPU OpenMP threads (<= 0 uses default)
 * \param[out] out_handle      Output handle; free with ``FLC_IsolationForestFree``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IsolationForestFitEx(const float* data_row_major,
                                              int64_t nrow,
                                              int32_t ncol,
                                              int32_t num_trees,
                                              int32_t max_samples,
                                              int32_t max_depth,
                                              int32_t min_samples_leaf,
                                              int32_t split_axis,
                                              int32_t oblique_num_features,
                                              int32_t max_features,
                                              int32_t bootstrap,
                                              int32_t use_cuda,
                                              int32_t gpu_device_id,
                                              uint64_t seed,
                                              int32_t num_threads,
                                              IsolationForestHandle* out_handle);

/*!
 * \brief Score rows with a fitted IsolationForestHandle, writing anomaly scores in (0, 1]
 *        (higher = more anomalous, matching Liu et al. 2008 / YDF IsolationForest).
 *
 * Thread-safe for concurrent scoring against the same handle; callers must not free
 * \p handle concurrently with scoring. Empty input (\p nrow == 0) succeeds as a no-op
 * after validating \p ncol and backend availability.
 *
 * \param handle         Fitted IsolationForestHandle
 * \param data_row_major Row-major float32 feature matrix (nrow * ncol)
 * \param nrow           Number of rows to score (>= 0)
 * \param ncol           Number of features (must match fitted model)
 * \param use_cuda       Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param num_threads    OpenMP threads on CPU (<= 0 uses default)
 * \param out_scores     Output buffer of length nrow receiving anomaly scores in (0, 1]
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IsolationForestScore(IsolationForestHandle handle,
                                              const float* data_row_major,
                                              int64_t nrow,
                                              int32_t ncol,
                                              int32_t use_cuda,
                                              int32_t num_threads,
                                              double* out_scores);

/*!
 * \brief Compute the scikit-learn decision offset from training anomaly scores and contamination.
 *
 * Computes the ``100 * contamination`` linear-interpolated percentile of negated anomaly scores.
 *
 * \param anomaly_scores Input anomaly scores of length nrow
 * \param nrow           Number of rows (>= 1)
 * \param contamination  Expected outlier fraction in (0, 0.5]
 * \param out_offset     Output decision offset
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IsolationForestComputeOffset(const double* anomaly_scores,
                                                      int64_t nrow,
                                                      double contamination,
                                                      double* out_offset);

/*!
 * \brief Save a fitted IsolationForestHandle and its decision offset to a native FLIF binary file.
 *
 * \param handle   Fitted IsolationForestHandle
 * \param offset   Decision offset to persist (finite double, e.g. -0.5)
 * \param filename Destination file path
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IsolationForestSaveToFile(IsolationForestHandle handle,
                                                   double offset,
                                                   const char* filename);

/*!
 * \brief Serialize a fitted IsolationForestHandle and its decision offset into a caller-provided buffer.
 *
 * Uses a two-call contract:
 * - Call with \p buffer_len == 0 (\p out_buffer may be nullptr) to query the exact required byte length
 *   in \p out_len without serializing the payload.
 * - Call with \p buffer_len >= required length and non-null \p out_buffer to write the little-endian
 *   FLIF binary payload. Passing a positive \p buffer_len smaller than the required length fails with -1
 *   after writing the required length into \p out_len.
 *
 * \param handle     Fitted IsolationForestHandle
 * \param offset     Decision offset to persist (finite double, e.g. -0.5)
 * \param buffer_len Capacity of \p out_buffer in bytes (0 to query size only)
 * \param out_len    Required/written byte length
 * \param out_buffer Output buffer (may be nullptr when \p buffer_len == 0)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IsolationForestSaveToBuffer(IsolationForestHandle handle,
                                                     double offset,
                                                     int64_t buffer_len,
                                                     int64_t* out_len,
                                                     char* out_buffer);

/*!
 * \brief Load an IsolationForestHandle and decision offset from a native FLIF binary file.
 *
 * \param filename      Path to FLIF binary file
 * \param gpu_device_id CUDA device ordinal (>= 0) to associate with the loaded model
 * \param out_handle    Output handle; free with FLC_IsolationForestFree
 * \param out_offset    Output decision offset (may be nullptr if unused)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IsolationForestLoadFromFile(const char* filename,
                                                     int32_t gpu_device_id,
                                                     IsolationForestHandle* out_handle,
                                                     double* out_offset);

/*!
 * \brief Deserialize an IsolationForestHandle and decision offset from a native FLIF binary buffer.
 *
 * \param buffer        Input buffer containing FLIF binary payload
 * \param buffer_len    Length of \p buffer in bytes
 * \param gpu_device_id CUDA device ordinal (>= 0) to associate with the loaded model
 * \param out_handle    Output handle; free with FLC_IsolationForestFree
 * \param out_offset    Output decision offset (may be nullptr if unused)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IsolationForestLoadFromBuffer(const char* buffer,
                                                       int64_t buffer_len,
                                                       int32_t gpu_device_id,
                                                       IsolationForestHandle* out_handle,
                                                       double* out_offset);

/*!
 * \brief Query metadata fields of a fitted or loaded IsolationForestHandle.
 *
 * Any output pointer may be nullptr if that field is not needed.
 *
 * \param handle                   Fitted or loaded IsolationForestHandle
 * \param out_num_trees            Output number of trees
 * \param out_max_samples          Output configured max_samples
 * \param out_effective_samples    Output effective subsample size psi
 * \param out_max_depth            Output maximum tree depth
 * \param out_min_samples_leaf     Output minimum samples per leaf
 * \param out_split_axis           Output split axis (0 = axis_aligned, 1 = sparse_oblique)
 * \param out_oblique_num_features Output oblique feature count (0 when axis_aligned)
 * \param out_num_features         Output number of input features
 * \param out_seed                 Output 64-bit Philox seed
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IsolationForestGetMetadata(IsolationForestHandle handle,
                                                    int32_t* out_num_trees,
                                                    int32_t* out_max_samples,
                                                    int32_t* out_effective_samples,
                                                    int32_t* out_max_depth,
                                                    int32_t* out_min_samples_leaf,
                                                    int32_t* out_split_axis,
                                                    int32_t* out_oblique_num_features,
                                                    int32_t* out_num_features,
                                                    uint64_t* out_seed);

/*!
 * \brief Free an IsolationForestHandle returned by FLC_IsolationForestFit or Load.
 *
 * \param handle Handle to free (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IsolationForestFree(IsolationForestHandle handle);

/*!
 * \brief Fit a native C++ multi-scale Random Fourier Feature Kernel Ridge (regression) or
 *        Kernel Logistic (binary) model with cross-validated L2 regularization and exact OOF predictions.
 *
 * Standardizes numeric columns unsupervised over positive-weight training rows (ignoring non-finite
 * entries, clipping to ``[-6, +6]``), expands features to ``[1, x_std, sqrt(2 / n_rff) * cos(W x_std + b)]``
 * across three RBF bandwidth scales ``{0.25, 1.0, 4.0} / D_active``, selects the best L2 regularization
 * strength across ``fold_ids``, writes out-of-fold predictions, and solves the final full-data weights.
 *
 * \param X                Row-major float32 feature matrix of shape ``(n_rows, n_cols)``
 * \param n_rows           Number of training rows (>= 2)
 * \param n_cols           Number of numeric columns (>= 1; ``1 + n_cols + n_rff <= 4096``)
 * \param y                Target vector of length ``n_rows`` (continuous for task=0, binary for task=1)
 * \param sample_weight    Optional non-negative sample weights of length ``n_rows`` (may be nullptr)
 * \param fold_ids         CV fold IDs of length ``n_rows`` (at least 2 folds with positive train/val weight)
 * \param task             0 = regression (Kernel Ridge), 1 = binary classification (Kernel Logistic)
 * \param n_rff            Number of random Fourier features (in ``[8, 2048]``)
 * \param seed             Deterministic 64-bit SplitMix64 seed
 * \param n_lambdas        Number of candidate lambdas in ``lambdas`` (0 uses built-in default grid)
 * \param lambdas          Optional positive candidate L2 strengths of length ``n_lambdas`` (may be nullptr if ``n_lambdas == 0``)
 * \param max_iter         Maximum Newton iterations for binary logistic (<= 0 defaults to 20)
 * \param num_threads      Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_mu          Output column means of length ``n_cols``
 * \param[out] out_inv_sd      Output column inverse standard deviations of length ``n_cols``
 * \param[out] out_W           Output row-major RFF frequency matrix of length ``n_rff * n_cols``
 * \param[out] out_b           Output RFF phase offsets of length ``n_rff``
 * \param[out] out_weights     Output final model weights of length ``1 + n_cols + n_rff``
 * \param[out] out_oof         Output out-of-fold predictions (regression values or binary raw logits) of length ``n_rows``
 * \param[out] out_best_lambda Optional (may be nullptr) selected L2 regularization strength
 * \param[out] out_cv_loss     Optional (may be nullptr) CV OOF RMSE (task=0) or binary logloss (task=1)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RFFKernelFitCV(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    const double* y,
    const double* sample_weight,
    const int32_t* fold_ids,
    int32_t task,
    int32_t n_rff,
    uint64_t seed,
    int32_t n_lambdas,
    const double* lambdas,
    int32_t max_iter,
    int32_t num_threads,
    double* out_mu,
    double* out_inv_sd,
    double* out_W,
    double* out_b,
    double* out_weights,
    double* out_oof,
    double* out_best_lambda,
    double* out_cv_loss);

/*!
 * \brief Predict raw regression values or binary log-odds with a fitted multi-scale RFFKernel model.
 *
 * \param X            Row-major float32 feature matrix of shape ``(n_rows, n_cols)`` (may be nullptr if ``n_rows == 0``)
 * \param n_rows       Number of rows to predict (>= 0)
 * \param n_cols       Number of numeric features (>= 1)
 * \param n_rff        Number of random Fourier features (>= 1)
 * \param mu           Fitted column means of length ``n_cols``
 * \param inv_sd       Fitted column inverse standard deviations of length ``n_cols``
 * \param W            Fitted row-major RFF frequency matrix of length ``n_rff * n_cols``
 * \param b            Fitted RFF phase offsets of length ``n_rff``
 * \param weights      Fitted model weights of length ``1 + n_cols + n_rff``
 * \param num_threads  Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_preds Output predictions of length ``n_rows`` (may be nullptr if ``n_rows == 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RFFKernelPredict(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    int32_t n_rff,
    const double* mu,
    const double* inv_sd,
    const double* W,
    const double* b,
    const double* weights,
    int32_t num_threads,
    double* out_preds);

/*!
 * \brief Fit a multi-scale RFF Kernel Logistic model for multiclass classification via CV-selected Böhning MM.
 *
 * \param X                 Row-major float32 feature matrix of shape ``(n_rows, n_cols)``
 * \param n_rows            Number of training rows (>= 2)
 * \param n_cols            Number of numeric features (>= 1)
 * \param y                 Integer class labels in ``[0, num_classes)`` of length ``n_rows``
 * \param sample_weight     Optional non-negative sample weights of length ``n_rows`` (nullable)
 * \param fold_ids          Integer CV fold labels of length ``n_rows`` (>= 2 distinct folds)
 * \param num_classes       Number of classes in ``[2, 64]``
 * \param n_rff             Number of random Fourier features in ``[8, 2048]`` (require ``1 + n_cols + n_rff <= 4096``)
 * \param seed              64-bit deterministic RNG seed
 * \param n_lambdas         Number of L2 candidates (0 uses built-in 6-point grid)
 * \param lambdas           Optional positive L2 regularization grid of length ``n_lambdas`` (nullable when 0)
 * \param max_iter          Maximum Böhning MM iterations per solve (<= 0 uses default 60)
 * \param num_threads       Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_mu       Fitted column means of length ``n_cols``
 * \param[out] out_inv_sd   Fitted inverse stds of length ``n_cols``
 * \param[out] out_W        Fitted RFF frequency matrix of length ``n_rff * n_cols``
 * \param[out] out_b        Fitted RFF phase offsets of length ``n_rff``
 * \param[out] out_weights  Fitted class weight matrix of length ``num_classes * (1 + n_cols + n_rff)``
 * \param[out] out_oof      Out-of-fold raw class logits of length ``n_rows * num_classes``
 * \param[out] out_best_lambda Optional CV-selected L2 strength (nullable)
 * \param[out] out_cv_loss  Optional CV multiclass logloss at ``best_lambda`` (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RFFKernelFitCVMulticlass(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    const double* y,
    const double* sample_weight,
    const int32_t* fold_ids,
    int32_t num_classes,
    int32_t n_rff,
    uint64_t seed,
    int32_t n_lambdas,
    const double* lambdas,
    int32_t max_iter,
    int32_t num_threads,
    double* out_mu,
    double* out_inv_sd,
    double* out_W,
    double* out_b,
    double* out_weights,
    double* out_oof,
    double* out_best_lambda,
    double* out_cv_loss);

/*!
 * \brief Predict raw multiclass logits with a fitted multiclass RFFKernel model.
 *
 * \param X            Row-major float32 feature matrix of shape ``(n_rows, n_cols)`` (nullable if ``n_rows == 0``)
 * \param n_rows       Number of rows to predict (>= 0)
 * \param n_cols       Number of numeric features (>= 1)
 * \param num_classes  Number of classes in ``[2, 64]``
 * \param n_rff        Number of random Fourier features (>= 1)
 * \param mu           Fitted column means of length ``n_cols``
 * \param inv_sd       Fitted inverse stds of length ``n_cols``
 * \param W            Fitted RFF frequency matrix of length ``n_rff * n_cols``
 * \param b            Fitted RFF phase offsets of length ``n_rff``
 * \param weights      Fitted class weights of length ``num_classes * (1 + n_cols + n_rff)``
 * \param num_threads  Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_preds Output raw logits of length ``n_rows * num_classes`` (nullable if ``n_rows == 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RFFKernelPredictMulticlass(
    const float* X,
    int64_t n_rows,
    int32_t n_cols,
    int32_t num_classes,
    int32_t n_rff,
    const double* mu,
    const double* inv_sd,
    const double* W,
    const double* b,
    const double* weights,
    int32_t num_threads,
    double* out_preds);

/*!
 * \brief Serialize a fitted RFFKernel model to a deterministic ``FLRF`` binary buffer.
 *
 * Call first with ``buffer_len == 0`` and ``out_buf == NULL`` to query the required byte length
 * in ``*out_len``, then allocate and call again to populate ``out_buf``.
 *
 * \param task            Task code: 0 = regression, 1 = binary, 2 = multiclass
 * \param num_classes     Number of classes (1 for regression/binary, ``2..64`` for multiclass)
 * \param n_cols          Number of numeric input columns (>= 1)
 * \param n_rff           Number of random Fourier features in ``[1, 2048]``
 * \param mu              Feature means of length ``n_cols``
 * \param inv_sd          Inverse feature standard deviations of length ``n_cols``
 * \param W               Random Fourier frequencies ``(n_rff, n_cols)`` row-major
 * \param b               Random Fourier phases of length ``n_rff``
 * \param weights         Fitted weights of length ``num_classes * (1 + n_cols + n_rff)``
 * \param col_indices     Optional column mapping indices of length ``num_col_indices`` (nullable when 0)
 * \param num_col_indices Length of ``col_indices`` (0 or ``n_cols``)
 * \param intercept       Optional additive scalar intercept (typically 0.0)
 * \param buffer_len      Capacity of ``out_buf`` in bytes (0 to query required size)
 * \param[out] out_len    Required byte length
 * \param[out] out_buf    Output buffer (may be NULL when querying size)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RFFKernelToBytes(
    int32_t task,
    int32_t num_classes,
    int32_t n_cols,
    int32_t n_rff,
    const double* mu,
    const double* inv_sd,
    const double* W,
    const double* b,
    const double* weights,
    const int32_t* col_indices,
    int32_t num_col_indices,
    double intercept,
    int64_t buffer_len,
    int64_t* out_len,
    uint8_t* out_buf);

/*!
 * \brief Query metadata of a serialized ``FLRF`` RFFKernel binary buffer produced by ``FLC_RFFKernelToBytes``.
 *
 * \param data                 Serialized ``FLRF`` byte buffer
 * \param len                  Byte length of ``data``
 * \param[out] out_task        Task code (0=regression, 1=binary, 2=multiclass; nullable)
 * \param[out] out_num_classes Number of classes (nullable)
 * \param[out] out_n_cols      Number of numeric input columns (nullable)
 * \param[out] out_n_rff       Number of random Fourier features (nullable)
 * \param[out] out_num_col_indices Number of stored column mapping indices (0 or ``n_cols``; nullable)
 * \param[out] out_intercept   Stored additive scalar intercept (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RFFKernelFromBytesInfo(
    const uint8_t* data,
    int64_t len,
    int32_t* out_task,
    int32_t* out_num_classes,
    int32_t* out_n_cols,
    int32_t* out_n_rff,
    int32_t* out_num_col_indices,
    double* out_intercept);

/*!
 * \brief Deserialize arrays from a serialized ``FLRF`` RFFKernel binary buffer into caller-allocated arrays.
 *
 * Query array dimensions first via ``FLC_RFFKernelFromBytesInfo``.
 *
 * \param data                 Serialized ``FLRF`` byte buffer
 * \param len                  Byte length of ``data``
 * \param[out] out_mu          Caller-allocated buffer of length ``n_cols``
 * \param[out] out_inv_sd      Caller-allocated buffer of length ``n_cols``
 * \param[out] out_W           Caller-allocated buffer of length ``n_rff * n_cols``
 * \param[out] out_b           Caller-allocated buffer of length ``n_rff``
 * \param[out] out_weights     Caller-allocated buffer of length ``num_classes * (1 + n_cols + n_rff)``
 * \param[out] out_col_indices Optional caller-allocated buffer of length ``num_col_indices`` (nullable when 0)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RFFKernelFromBytes(
    const uint8_t* data,
    int64_t len,
    double* out_mu,
    double* out_inv_sd,
    double* out_W,
    double* out_b,
    double* out_weights,
    int32_t* out_col_indices);

/*! \brief Opaque handle for a CV-bagged native C++/CUDA TabM Periodic-Embedding BatchEnsemble MLP. */
typedef void* NeuralTabularHandle;

/*!
 * \brief Fit a CV-bagged TabM-mini Periodic-Embedding + Categorical-Embedding BatchEnsemble MLP natively on CUDA/CPU.
 *
 * \param X_num           Optional float32 row-major numeric matrix ``(n_rows, n_num)`` (nullable when ``n_num == 0``)
 * \param n_rows          Number of training rows (>= 4)
 * \param n_num           Number of numeric features (>= 0)
 * \param X_cat           Optional int32 row-major categorical codes ``(n_rows, n_cat)`` (negative = missing; nullable when ``n_cat == 0``)
 * \param n_cat           Number of categorical features (>= 0; require ``1 <= n_num + n_cat <= 65536``)
 * \param y               Target values of length ``n_rows`` (regression float, binary > 0 vs <= 0, or integer class in ``[0, num_classes)``)
 * \param fold_ids        Integer CV fold IDs of length ``n_rows`` (2..256 distinct folds; each fold must leave >= 2 training rows)
 * \param task            Task code: 0 = regression, 1 = binary, 2 = multiclass
 * \param num_classes     Number of classes (1 for regression/binary, ``2..64`` for multiclass)
 * \param k_members       Number of BatchEnsemble members in ``[1, 16]``
 * \param hidden_dim      Hidden layer width (0 = auto 128/192, or ``[16, 512]``)
 * \param max_epochs      Maximum training epochs per fold in ``[1, 1000]``
 * \param patience        Early-stopping patience in epochs ``[1, 500]``
 * \param learning_rate   Peak AdamW learning rate (> 0)
 * \param weight_decay    AdamW weight decay (>= 0)
 * \param dropout         Hidden dropout rate in ``[0.0, 0.5]``
 * \param seed            64-bit deterministic RNG seed
 * \param use_cuda        Non-zero to run on GPU when CUDA is available (falls back to CPU otherwise)
 * \param num_threads     OpenMP thread count (<= 0 uses default)
 * \param[out] out_oof    Caller-allocated OOF raw predictions (length ``n_rows`` or ``n_rows * num_classes``)
 * \param[out] out_cv_loss Optional mean CV validation loss (nullable)
 * \param[out] out_handle Output ``NeuralTabularHandle``; free with ``FLC_NeuralTabularFree``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NeuralTabularFitCV(
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    const double* y,
    const int32_t* fold_ids,
    int32_t task,
    int32_t num_classes,
    int32_t k_members,
    int32_t hidden_dim,
    int32_t max_epochs,
    int32_t patience,
    float learning_rate,
    float weight_decay,
    float dropout,
    uint64_t seed,
    int32_t use_cuda,
    int32_t num_threads,
    double* out_oof,
    double* out_cv_loss,
    NeuralTabularHandle* out_handle);

/*!
 * \brief Extended ``FLC_NeuralTabularFitCV`` adding an optional native wall-clock time limit.
 *
 * Divides remaining time across CV folds so every fold receives balanced epochs and valid OOF predictions.
 *
 * \param X_num           Optional float32 row-major numeric matrix ``(n_rows, n_num)`` (nullable when ``n_num == 0``)
 * \param n_rows          Number of training rows (>= 4)
 * \param n_num           Number of numeric features (>= 0)
 * \param X_cat           Optional int32 row-major categorical codes ``(n_rows, n_cat)`` (nullable when ``n_cat == 0``)
 * \param n_cat           Number of categorical features (>= 0; require ``1 <= n_num + n_cat <= 65536``)
 * \param y               Target values of length ``n_rows``
 * \param fold_ids        Integer CV fold IDs of length ``n_rows`` (2..256 distinct folds)
 * \param task            Task code: 0 = regression, 1 = binary, 2 = multiclass
 * \param num_classes     Number of classes (1 for regression/binary, ``2..64`` for multiclass)
 * \param k_members       Number of BatchEnsemble members in ``[1, 16]``
 * \param hidden_dim      Hidden layer width (0 = auto 128/192, or ``[16, 512]``)
 * \param max_epochs      Maximum training epochs per fold in ``[1, 1000]``
 * \param patience        Early-stopping patience in epochs ``[1, 500]``
 * \param learning_rate   Peak AdamW learning rate (> 0)
 * \param weight_decay    AdamW weight decay (>= 0)
 * \param dropout         Hidden dropout rate in ``[0.0, 0.5]``
 * \param seed            64-bit deterministic RNG seed
 * \param use_cuda        Non-zero to run on GPU when CUDA is available (falls back to CPU otherwise)
 * \param num_threads     OpenMP thread count (<= 0 uses default)
 * \param time_limit_sec  Wall-clock budget in seconds (``0`` = unlimited; must be finite and ``>= 0``).
 * \param[out] out_oof    Caller-allocated OOF raw predictions (length ``n_rows`` or ``n_rows * num_classes``)
 * \param[out] out_cv_loss Optional mean CV validation loss (nullable)
 * \param[out] out_handle Output ``NeuralTabularHandle``; free with ``FLC_NeuralTabularFree``
 * \param[out] out_time_limit_reached Optional int receiving ``1`` if any fold stopped early due to the deadline, else ``0``.
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NeuralTabularFitCVEx(
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    const double* y,
    const int32_t* fold_ids,
    int32_t task,
    int32_t num_classes,
    int32_t k_members,
    int32_t hidden_dim,
    int32_t max_epochs,
    int32_t patience,
    float learning_rate,
    float weight_decay,
    float dropout,
    uint64_t seed,
    int32_t use_cuda,
    int32_t num_threads,
    double time_limit_sec,
    double* out_oof,
    double* out_cv_loss,
    NeuralTabularHandle* out_handle,
    int* out_time_limit_reached);

/*!
 * \brief Extended ``FLC_NeuralTabularFitCVEx`` with explicit multi-backend device selection (CPU, CUDA, Apple Metal, or auto).
 *
 * \param X_num           Optional float32 row-major numeric matrix ``(n_rows, n_num)`` (nullable when ``n_num == 0``)
 * \param n_rows          Number of training rows (>= 4)
 * \param n_num           Number of numeric features (>= 0)
 * \param X_cat           Optional int32 row-major categorical codes ``(n_rows, n_cat)`` (nullable when ``n_cat == 0``)
 * \param n_cat           Number of categorical features (>= 0; require ``1 <= n_num + n_cat <= 65536``)
 * \param y               Target values of length ``n_rows``
 * \param fold_ids        Integer CV fold IDs of length ``n_rows`` (2..256 distinct folds)
 * \param task            Task code: 0 = regression, 1 = binary, 2 = multiclass
 * \param num_classes     Number of classes (1 for regression/binary, ``2..64`` for multiclass)
 * \param k_members       Number of BatchEnsemble members in ``[1, 16]``
 * \param hidden_dim      Hidden layer width (0 = auto 128/192, or ``[16, 512]``)
 * \param max_epochs      Maximum training epochs per fold in ``[1, 1000]``
 * \param patience        Early-stopping patience in epochs ``[1, 500]``
 * \param learning_rate   Peak AdamW learning rate (> 0)
 * \param weight_decay    AdamW weight decay (>= 0)
 * \param dropout         Hidden dropout rate in ``[0.0, 0.5]``
 * \param seed            64-bit deterministic RNG seed
 * \param device_mode     Backend selector: -1 = auto (CUDA -> Metal -> CPU), 0 = CPU, 1 = CUDA, 2 = Apple Metal
 * \param num_threads     OpenMP thread count (<= 0 uses default)
 * \param time_limit_sec  Wall-clock budget in seconds (``0`` = unlimited; must be finite and ``>= 0``).
 * \param[out] out_oof    Caller-allocated OOF raw predictions (length ``n_rows`` or ``n_rows * num_classes``)
 * \param[out] out_cv_loss Optional mean CV validation loss (nullable)
 * \param[out] out_handle Output ``NeuralTabularHandle``; free with ``FLC_NeuralTabularFree``
 * \param[out] out_time_limit_reached Optional int receiving ``1`` if any fold stopped early due to the deadline, else ``0``.
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NeuralTabularFitCVEx2(
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    const double* y,
    const int32_t* fold_ids,
    int32_t task,
    int32_t num_classes,
    int32_t k_members,
    int32_t hidden_dim,
    int32_t max_epochs,
    int32_t patience,
    float learning_rate,
    float weight_decay,
    float dropout,
    uint64_t seed,
    int32_t device_mode,
    int32_t num_threads,
    double time_limit_sec,
    double* out_oof,
    double* out_cv_loss,
    NeuralTabularHandle* out_handle,
    int* out_time_limit_reached);

/*!
 * \brief Predict raw regression values, binary log-odds, or centered multiclass log-probs using a fitted NeuralTabularHandle.
 *
 * \param handle        Fitted ``NeuralTabularHandle``
 * \param X_num         Optional float32 row-major numeric matrix ``(n_rows, n_num)`` (nullable if ``n_num == 0`` or ``n_rows == 0``)
 * \param n_rows        Number of rows to predict (>= 0)
 * \param n_num         Number of numeric features (must match fitted model)
 * \param X_cat         Optional int32 row-major categorical codes ``(n_rows, n_cat)`` (nullable if ``n_cat == 0`` or ``n_rows == 0``)
 * \param n_cat         Number of categorical features (must match fitted model)
 * \param use_cuda      Non-zero to run inference on GPU when CUDA is available
 * \param num_threads   OpenMP thread count (<= 0 uses default)
 * \param[out] out_preds Caller-allocated output predictions (length ``n_rows`` or ``n_rows * num_classes``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NeuralTabularPredict(
    NeuralTabularHandle handle,
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    int32_t use_cuda,
    int32_t num_threads,
    double* out_preds);

/*!
 * \brief Predict using a fitted ``NeuralTabularHandle`` with explicit output buffer capacity validation.
 *
 * \param handle        Fitted ``NeuralTabularHandle``
 * \param X_num         Optional float32 row-major numeric matrix ``(n_rows, n_num)`` (nullable if ``n_num == 0`` or ``n_rows == 0``)
 * \param n_rows        Number of rows to predict (>= 0)
 * \param n_num         Number of numeric features (must match fitted model)
 * \param X_cat         Optional int32 row-major categorical codes ``(n_rows, n_cat)`` (nullable if ``n_cat == 0`` or ``n_rows == 0``)
 * \param n_cat         Number of categorical features (must match fitted model)
 * \param use_cuda      Non-zero to run inference on GPU when CUDA is available
 * \param num_threads   OpenMP thread count (<= 0 uses default)
 * \param out_preds_len Caller-allocated length of ``out_preds`` in doubles (must be >= ``n_rows * num_classes``)
 * \param[out] out_preds Caller-allocated output predictions (length >= ``n_rows * num_classes``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NeuralTabularPredictEx(
    NeuralTabularHandle handle,
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    int32_t use_cuda,
    int32_t num_threads,
    int64_t out_preds_len,
    double* out_preds);

/*!
 * \brief Extended ``FLC_NeuralTabularPredictEx`` with explicit multi-backend device selection (CPU, CUDA, Apple Metal, or auto).
 *
 * \param handle        Fitted ``NeuralTabularHandle``
 * \param X_num         Optional float32 row-major numeric matrix ``(n_rows, n_num)`` (nullable if ``n_num == 0`` or ``n_rows == 0``)
 * \param n_rows        Number of rows to predict (>= 0)
 * \param n_num         Number of numeric features (must match fitted model)
 * \param X_cat         Optional int32 row-major categorical codes ``(n_rows, n_cat)`` (nullable if ``n_cat == 0`` or ``n_rows == 0``)
 * \param n_cat         Number of categorical features (must match fitted model)
 * \param device_mode   Backend selector: -1 = auto (CUDA -> Metal -> CPU), 0 = CPU, 1 = CUDA, 2 = Apple Metal
 * \param num_threads   OpenMP thread count (<= 0 uses default)
 * \param out_preds_len Caller-allocated length of ``out_preds`` in doubles (must be >= ``n_rows * num_classes``)
 * \param[out] out_preds Caller-allocated output predictions (length >= ``n_rows * num_classes``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NeuralTabularPredictEx2(
    NeuralTabularHandle handle,
    const float* X_num,
    int64_t n_rows,
    int32_t n_num,
    const int32_t* X_cat,
    int32_t n_cat,
    int32_t device_mode,
    int32_t num_threads,
    int64_t out_preds_len,
    double* out_preds);

/*!
 * \brief Query fitted metadata dimensions from a ``NeuralTabularHandle``.
 *
 * \param handle               Fitted ``NeuralTabularHandle``
 * \param[out] out_task        Optional task code (0=regression, 1=binary, 2=multiclass; nullable)
 * \param[out] out_num_classes Optional output class count (1 for scalar, 2..64 for multiclass; nullable)
 * \param[out] out_n_num       Optional expected numeric feature count (nullable)
 * \param[out] out_n_cat       Optional expected categorical feature count (nullable)
 * \param[out] out_k_members   Optional BatchEnsemble member count K (nullable)
 * \param[out] out_hidden_dim  Optional hidden layer width (nullable)
 * \param[out] out_n_folds     Optional number of bagged CV folds (nullable)
 * \param[out] out_cv_loss     Optional fitted CV loss (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NeuralTabularGetInfo(
    NeuralTabularHandle handle,
    int32_t* out_task,
    int32_t* out_num_classes,
    int32_t* out_n_num,
    int32_t* out_n_cat,
    int32_t* out_k_members,
    int32_t* out_hidden_dim,
    int32_t* out_n_folds,
    double* out_cv_loss);

/*!
 * \brief Serialize a fitted ``NeuralTabularHandle`` to a compact binary byte buffer.
 *
 * Pass ``out_buf == nullptr`` (with ``buffer_len == 0``) to query the required byte length in ``out_len``.
 * Passing a non-null ``out_buf`` with ``buffer_len < *out_len`` returns -1 (error) after writing ``*out_len``.
 *
 * \param handle          Fitted ``NeuralTabularHandle``
 * \param buffer_len      Caller buffer capacity in bytes (0 when ``out_buf == nullptr``)
 * \param[out] out_len    Required byte length
 * \param[out] out_buf    Caller-allocated byte buffer (nullable when querying length)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NeuralTabularToBytes(
    NeuralTabularHandle handle,
    int64_t buffer_len,
    int64_t* out_len,
    uint8_t* out_buf);

/*!
 * \brief Deserialize a ``NeuralTabularHandle`` from bytes produced by ``FLC_NeuralTabularToBytes``.
 *
 * \param data            Serialized byte buffer
 * \param len             Byte buffer length
 * \param[out] out_handle Output ``NeuralTabularHandle``; free with ``FLC_NeuralTabularFree``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NeuralTabularFromBytes(
    const uint8_t* data,
    int64_t len,
    NeuralTabularHandle* out_handle);

/*!
 * \brief Free a ``NeuralTabularHandle`` returned by ``FLC_NeuralTabularFitCV`` or ``FLC_NeuralTabularFromBytes``.
 *
 * \param handle Handle to free (nullable no-op)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_NeuralTabularFree(NeuralTabularHandle handle);

/*!
 * \brief Create a native C++ hybrid additive ``CompositeBoosting`` Booster (``FLCC`` v2) combining
 *        an optional primary GBDT, optional clipped/weighted linear-tree GBDT, optional ``log1p``
 *        Duan-smearing GBDT terms, optional serialized ``RFFKernel`` model, optional
 *        ``NeuralTabularModel`` terms, scalar or per-class intercepts, and optional temperature scaling.
 *
 * Persists natively in both ``FLCC`` v2 binary and ``composite`` v2 text formats and supports
 * ``FLC_CompressAuto`` compression.
 *
 * \param num_raw_features       Raw input feature count (> 0; may be <= 0 to infer from GBDT submodels)
 * \param primary_handle         Optional primary GBDT ``BoosterHandle`` (may be NULL)
 * \param linear_handle          Optional linear-tree GBDT ``BoosterHandle`` (may be NULL)
 * \param linear_weight          Weight multiplied onto the (optionally clipped) linear booster output
 * \param has_linear_clip        Non-zero to clamp linear raw margin to ``[linear_clip_lo, linear_clip_hi]``
 * \param linear_clip_lo         Lower clip bound for linear booster (used when ``has_linear_clip != 0``)
 * \param linear_clip_hi         Upper clip bound for linear booster (used when ``has_linear_clip != 0``)
 * \param log1p_handles          Optional array of ``num_log1p`` GBDT handles trained on ``log1p(y)``
 * \param log1p_weights          Optional array of ``num_log1p`` blend weights
 * \param log1p_smearings        Optional array of ``num_log1p`` positive Duan smearing factors
 * \param log1p_z_lo             Optional array of ``num_log1p`` lower log-space clip bounds
 * \param log1p_z_hi             Optional array of ``num_log1p`` upper log-space clip bounds
 * \param num_log1p              Number of ``log1p`` terms (>= 0; requires ``num_classes == 1`` when > 0)
 * \param rff_bytes              Optional serialized ``FLRF`` RFFKernel buffer (nullable when ``rff_bytes_len == 0``)
 * \param rff_bytes_len          Byte length of ``rff_bytes`` (0 if no RFF term)
 * \param rff_weight             Blend weight for the RFF term
 * \param rff_col_indices        Optional numeric column map of length ``num_rff_cols`` (nullable when 0)
 * \param num_rff_cols           Number of RFF column indices (0 to use model default/identity, else ``n_cols``)
 * \param neural_handles         Optional array of ``num_neural`` ``NeuralTabularHandle`` models
 * \param neural_weights         Optional array of ``num_neural`` blend weights (or family weights when ``neural_group_ids != NULL``)
 * \param neural_group_ids       Optional array of ``num_neural`` non-negative family group IDs; when non-NULL, each member's weight is divided natively by its group's member count (nullable)
 * \param neural_num_col_indices Concatenated numeric raw column indices for neural terms (CSR-indexed by offsets)
 * \param neural_num_col_offsets Optional CSR offsets of length ``num_neural + 1`` (nullable when all ``n_num == 0``)
 * \param neural_cat_col_indices Concatenated categorical raw column indices for neural terms (CSR-indexed by offsets)
 * \param neural_cat_col_offsets Optional CSR offsets of length ``num_neural + 1`` (nullable when all ``n_cat == 0``)
 * \param num_neural             Number of neural terms (>= 0)
 * \param scalar_intercept       Additive scalar intercept (used when ``num_class_intercepts == 0``)
 * \param class_intercepts       Optional per-class intercept array of length ``num_class_intercepts`` (nullable when 0)
 * \param num_class_intercepts   Length of ``class_intercepts`` (0 or ``num_classes``)
 * \param temperature            Positive finite temperature divisor applied before objective conversion (1.0 = none)
 * \param is_binary              Non-zero for binary classification (requires ``num_classes == 1``)
 * \param num_classes            Number of output classes (1 for regression/binary, ``2..64`` for multiclass)
 * \param objective_str          Optional objective string override (NULL/empty infers from ``is_binary`` / ``num_classes``)
 * \param[out] out_handle        Newly allocated composite ``BoosterHandle`` (free with ``FLC_BoosterFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreateCompositeHybrid(
    int32_t num_raw_features,
    BoosterHandle primary_handle,
    BoosterHandle linear_handle,
    double linear_weight,
    int has_linear_clip,
    double linear_clip_lo,
    double linear_clip_hi,
    const BoosterHandle* log1p_handles,
    const double* log1p_weights,
    const double* log1p_smearings,
    const double* log1p_z_lo,
    const double* log1p_z_hi,
    int32_t num_log1p,
    const uint8_t* rff_bytes,
    int64_t rff_bytes_len,
    double rff_weight,
    const int32_t* rff_col_indices,
    int32_t num_rff_cols,
    const NeuralTabularHandle* neural_handles,
    const double* neural_weights,
    const int32_t* neural_group_ids,
    const int32_t* neural_num_col_indices,
    const int32_t* neural_num_col_offsets,
    const int32_t* neural_cat_col_indices,
    const int32_t* neural_cat_col_offsets,
    int32_t num_neural,
    double scalar_intercept,
    const double* class_intercepts,
    int32_t num_class_intercepts,
    double temperature,
    int is_binary,
    int32_t num_classes,
    const char* objective_str,
    BoosterHandle* out_handle);

/*!
 * \brief Build the training targets of a two-model signed magnitude candidate.
 *
 * The size model is an L2 regression on ``S`` with the row's own weight ``w``. The direction model is a
 * ``cross_entropy`` model on ``(1 + D / S) / 2`` with weight ``w * S``, trained on the rows where that weight is positive.
 * Without separate magnitudes, ``S = |y|`` and ``D = y``; with them, ``S = positive + negative`` and
 * ``D = positive - negative``. A cap is applied to ``S`` first, then ``D`` is clamped to ``[-S, S]``, and only then the
 * ratio is taken, so the direction target always lies in ``[0, 1]``. It is 0.5 where ``S`` is 0.
 *
 * \param y                    Signed target of length ``num_data``; may be NULL when both magnitudes are given
 * \param positive             Upward magnitudes, finite and >= 0 (nullable; both magnitudes or neither)
 * \param negative             Downward magnitudes, finite and >= 0 (nullable; both magnitudes or neither)
 * \param weights              Row weights (nullable for 1)
 * \param num_data             Number of rows
 * \param magnitude_cap        Upper bound on ``S``, finite and > 0; 0 means no bound
 * \param[out] out_size             Targets of the size model, length ``num_data``
 * \param[out] out_direction        Targets of the direction model, length ``num_data``
 * \param[out] out_direction_weight Weights of the direction model, length ``num_data``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BuildSignedMagnitudeTargets(
    const float* y,
    const double* positive,
    const double* negative,
    const float* weights,
    int64_t num_data,
    double magnitude_cap,
    float* out_size,
    float* out_direction,
    float* out_direction_weight);

/*!
 * \brief Train a two-model signed magnitude candidate with repeated cross-validation.
 *
 * Inside every fold of every repeat, an L2 size model and a cross-entropy direction model are trained on the targets of
 * ``FLC_BuildSignedMagnitudeTargets``. Their out-of-fold predictions are combined to
 * ``min(max(0, size), magnitude_cap) * (2 * q - 1)`` for each repeat, and the combined values are averaged over the
 * repeats. Row weights of the Dataset are used once in each model. The direction weights ``w * S`` of a training fold are
 * divided by their mean ``S``, so that regularization does not depend on the unit of the target.
 *
 * Both returned Boosters have one output per completed (repeat, fold) pair, in the same order, so
 * ``FLC_BoosterCreateSignedMagnitude`` combines each pair before averaging. The labels and weights of the Datasets are
 * replaced during training and put back before the function returns.
 *
 * Needs ``objective=regression``. ``reg_sqrt``, ``linear_tree``, ``split_axis=sparse_oblique``, ``tree_mode=vector_leaf``,
 * ``boosting=rf``, ``monotone_constraints`` and an init score are refused.
 *
 * \param train_data                Dataset with the signed target as label (read only for the row count and restored
 *                                  labels when ``positive`` and ``negative`` are given)
 * \param nested_fold_datasets      Optional per-fold Datasets with fold-clean encodings, as in ``FLC_EnsembleTrainGroup``
 * \param num_nested_fold_datasets  0 or ``nfold``
 * \param repeat_use_nested         Optional ``n_repeats`` flags: which repeats use the nested Datasets (NULL = all)
 * \param base_parameters           Training parameters
 * \param param_override            Parameters of this candidate that override ``base_parameters`` (nullable)
 * \param spec_index                Index of the candidate, used to derive its seeds
 * \param num_iterations            Maximum number of boosting rounds of each model
 * \param early_stopping_rounds     Early stopping patience of each model on its own held-out loss; 0 uses
 *                                  ``early_stopping_round`` of the parameters (off by default)
 * \param feature_mask              Optional mask of ``num_mask_features`` allowed features (nullable)
 * \param num_mask_features         Length of ``feature_mask``
 * \param positive                  Optional upward magnitudes, length ``num_data`` (nullable; both or neither)
 * \param negative                  Optional downward magnitudes, length ``num_data`` (nullable; both or neither)
 * \param magnitude_cap             Upper bound on the magnitude in training and prediction; 0 means no bound
 * \param nfold                     Number of folds, in [2, 256]
 * \param n_repeats                 Number of repeats, >= 1
 * \param repeated_fold_ids         ``n_repeats * num_data`` fold ids, one repeat after the other
 * \param num_data                  Number of rows
 * \param is_cuda                   Non-zero to train on CUDA
 * \param seed                      Base seed
 * \param base_seed_offset          Offset added to the seed
 * \param time_limit_sec            Soft time limit for all repeats; 0 means no limit
 * \param[out] out_size_booster      Size model, or NULL when no repeat completed (free with ``FLC_BoosterFree``)
 * \param[out] out_direction_booster Direction model, or NULL when no repeat completed (free with ``FLC_BoosterFree``)
 * \param[out] out_best_iterations   Optional ``2 * n_repeats * nfold`` values: the size models, then the direction models
 * \param[out] out_oof_preds         Optional ``num_data`` combined out-of-fold predictions (NaN when no repeat completed)
 * \param[out] out_completed_reps    Optional number of completed repeats
 * \param[out] out_time_limit_reached Optional flag: the time limit stopped training early
 * \param[out] out_train_s           Optional training time in seconds
 * \param[out] out_trees_trained     Optional number of trees trained in both models
 * \param[out] out_effective_trees   Optional number of trees kept in both models
 * \param[out] out_peak_vram_mb      Optional largest device memory use in MB; 0 where the trainer does not measure it
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainSignedMagnitude(
    DatasetHandle train_data,
    const DatasetHandle* nested_fold_datasets,
    int num_nested_fold_datasets,
    const uint8_t* repeat_use_nested,
    const char* base_parameters,
    const char* param_override,
    int spec_index,
    int num_iterations,
    int early_stopping_rounds,
    const uint8_t* feature_mask,
    int num_mask_features,
    const double* positive,
    const double* negative,
    double magnitude_cap,
    int nfold,
    int n_repeats,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    int is_cuda,
    int seed,
    int base_seed_offset,
    double time_limit_sec,
    BoosterHandle* out_size_booster,
    BoosterHandle* out_direction_booster,
    int* out_best_iterations,
    double* out_oof_preds,
    int* out_completed_reps,
    int* out_time_limit_reached,
    double* out_train_s,
    int64_t* out_trees_trained,
    int64_t* out_effective_trees,
    double* out_peak_vram_mb);

/*!
 * \brief Combine a size model and a direction model into one signed Booster.
 *
 * Predicts the mean over the K outputs of ``min(max(0, size[k]), magnitude_cap) * (2 * q[k] - 1)``, where ``q[k]`` is the
 * sigmoid of output k of the direction model. Merge models of several seeds or folds with
 * ``FLC_EnsembleMergeBoosters(..., strided_members=1, ...)`` first, in the same order for both, so that each pair is
 * combined before averaging. The result is a ``CompositeBoosting`` Booster stored as ``FLCC`` v3 or ``composite`` text v3.
 *
 * Both models must have been trained on the same feature names in the same order.
 *
 * \param size_handle             GBDT with K outputs, trained on magnitudes
 * \param direction_handle        GBDT with K outputs, trained with ``objective=cross_entropy``
 * \param size_num_iteration      Iterations of the size model to keep, e.g. its best iteration; <= 0 means all
 * \param direction_num_iteration Iterations of the direction model to keep; <= 0 means all
 * \param magnitude_cap           Upper bound on the predicted magnitude; 0 means no bound
 * \param[out] out_handle         New Booster (free with ``FLC_BoosterFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterCreateSignedMagnitude(
    BoosterHandle size_handle,
    BoosterHandle direction_handle,
    int size_num_iteration,
    int direction_num_iteration,
    double magnitude_cap,
    BoosterHandle* out_handle);

/*!
 * \brief Create a Booster that adds weighted signed magnitude Boosters to another Booster.
 *
 * \param base_handle   Single-output GBDT, or hybrid composite Booster, with an identity output and
 *                      temperature 1 (NULL for the terms alone)
 * \param term_handles  Boosters made by ``FLC_BoosterCreateSignedMagnitude``
 * \param weights       Weight of each term, finite; a term with weight 0 keeps its feature schema,
 *                      with constant 0 trees
 * \param num_terms     Number of terms (>= 1)
 * \param intercept     Constant added to the prediction of the base
 * \param[out] out_handle New Booster (free with ``FLC_BoosterFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_BoosterAddSignedMagnitudeTerms(
    BoosterHandle base_handle,
    const BoosterHandle* term_handles,
    const double* weights,
    int32_t num_terms,
    double intercept,
    BoosterHandle* out_handle);

/*!
 * \brief Select up to ``top_k`` diverse finite candidate families from Stage-1 screening OOF losses.
 *
 * Excludes non-finite candidate losses (failing if zero finite candidates exist), preserves the
 * overall top ``max(1, eff_k / 2)`` finite families by lowest OOF loss, then makes best-effort
 * archetype-quota passes (up to ``min_per_archetype`` per archetype, ordered by archetype champion
 * loss, subject to remaining capacity), and fills remaining slots up to ``eff_k`` by lowest OOF
 * loss. Selected indices are written in ascending order.
 *
 * \param n_families            Number of candidate families (>= 1)
 * \param oof_losses            Stage-1 OOF loss per family of length ``n_families`` (lower is better)
 * \param archetype_ids         Optional structural archetype ID per family of length ``n_families`` (may be nullptr)
 * \param top_k                 Maximum number of families to promote (>= 1)
 * \param min_per_archetype     Best-effort target per present structural archetype (>= 0)
 * \param[out] out_selected_indices  Output buffer of length ``min(top_k, n_families)`` receiving sorted indices
 * \param[out] out_num_selected      Optional (may be nullptr) actual number of selected indices written
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleSelectDiverseTopK(
    int n_families,
    const double* oof_losses,
    const int32_t* archetype_ids,
    int top_k,
    int min_per_archetype,
    int32_t* out_selected_indices,
    int* out_num_selected);

/*!
 * \brief Fit a fixed two-level regression blend: average the members of each group, then average the groups.
 *
 * Here a "group" is a set of candidate columns that share their mass, such as replicate fits of one model. (In
 * ``FLC_EnsembleSelectAndMerge`` a "family" is a single candidate column.) The labels do not affect the weights.
 * By default every group has equal mass and every member has an equal share of its group. The order of the steps is:
 *
 * 1. with ``standardize_members != 0``, turn each member into ``(x - mean) / std``;
 * 2. take the weighted mean of the members of each group;
 * 3. with ``standardize_groups != 0``, turn each group mean into ``(u - mean) / std``;
 * 4. take the weighted mean of the groups.
 *
 * The result is flattened to one weight per candidate and one intercept, so ``sum_j x[j] * out_weights[j] +
 * *out_intercept`` is the blend. Pass both to ``FLC_EnsembleMergeBoostersWithIntercept`` as they are: the weights of
 * a standardized blend do not sum to 1 and must not be normalized again. The merge combines raw scores, so it matches
 * the blend only for objectives whose prediction is the raw score (not for log-link ones such as ``poisson``). A standardized blend is in units of
 * standard deviations, not in units of the target.
 *
 * Moments are weighted population moments (divisor ``sum(sample_weight)``). Rows with zero weight do not affect
 * them. ``out_weights`` and ``out_intercept`` use all rows. With ``fold_ids``, ``out_oof_pred`` and ``out_oof_loss``
 * use, for the rows of each fold, moments of the other folds only.
 *
 * A column or group mean that is constant (up to rounding) contributes 0 where it would be standardized, and its
 * mass is not given to the others; a warning is logged if this happens in the fit on all rows. Members and groups
 * with weight 0 get weight 0. The call fails if a candidate is missing from ``member_candidates`` or listed twice, if
 * an index is out of range, if a group has no members, if all members of a group with positive mass have weight 0,
 * if an input is not finite, if the squares of values to standardize overflow or underflow, or if a fold leaves no
 * training rows with positive weight.
 *
 * The matrix is in host memory and the fit runs on the CPU (OpenMP), like the other ensemble selectors. The result
 * does not depend on ``num_threads``.
 *
 * \param oof_raw Row-major ``(n_rows, n_candidates)`` matrix of predictions. For a merge, random forests must be on the
 *                scale of their averaged output, not the raw sum over trees
 * \param y Optional length-``n_rows`` target, used only for ``out_oof_loss`` (nullable)
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (nullable)
 * \param fold_ids Optional length-``n_rows`` fold IDs for held-out predictions (nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_candidates Number of candidate columns (> 0)
 * \param member_candidates Length-``num_members`` candidate index of each member; lists every candidate once
 * \param member_groups Length-``num_members`` group index ``[0, num_groups)`` of each member, or -1 to exclude it
 * \param member_weights Optional length-``num_members`` non-negative weights within the group (nullable for equal)
 * \param num_members Number of entries in the mapping
 * \param group_weights Optional length-``num_groups`` non-negative group masses (nullable for equal)
 * \param num_groups Number of groups (> 0)
 * \param standardize_members Non-zero to standardize members before averaging them within a group
 * \param standardize_groups Non-zero to standardize the group means before averaging them
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_weights Length-``n_candidates`` flattened weights
 * \param[out] out_intercept Flattened intercept
 * \param[out] out_oof_pred Optional length-``n_rows`` blend predictions, held out if ``fold_ids`` is given (nullable)
 * \param[out] out_oof_loss Optional weighted RMSE of those predictions, NaN without ``y`` (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleFitGroupBalancedBlend(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_candidates,
    const int* member_candidates,
    const int* member_groups,
    const double* member_weights,
    int num_members,
    const double* group_weights,
    int num_groups,
    int standardize_members,
    int standardize_groups,
    int num_threads,
    double* out_weights,
    double* out_intercept,
    double* out_oof_pred,
    double* out_oof_loss);

/*!
 * \brief CUDA-accelerated fixed two-level group-balanced regression blend over host or device OOF matrices.
 *
 * CUDA counterpart to ``FLC_EnsembleFitGroupBalancedBlend``. Accepts ``oof_raw``, ``y``, ``sample_weight``,
 * ``fold_ids``, and ``out_oof_pred`` as either CUDA device/managed pointers or host pointers. When inputs and
 * ``out_oof_pred`` (or ``out_oof_pred == NULL``) reside on device, all per-fold/per-group weighted moments,
 * held-out predictions, and weighted RMSE are computed on GPU without any row-sized host copy, reading back
 * only the compact moment summaries, weights, intercept, and scalar loss.
 *
 * \param oof_raw Row-major ``(n_rows, n_candidates)`` predictions (CUDA device or host pointer)
 * \param y Optional length-``n_rows`` target used only for ``out_oof_loss`` (CUDA device or host pointer, nullable)
 * \param sample_weight Optional length-``n_rows`` non-negative sample weights (CUDA device or host pointer, nullable)
 * \param fold_ids Optional length-``n_rows`` uint8 fold IDs for held-out predictions (CUDA device or host pointer, nullable)
 * \param n_rows Number of rows (> 0)
 * \param n_candidates Number of candidate columns (> 0)
 * \param member_candidates Host length-``num_members`` candidate index of each member
 * \param member_groups Host length-``num_members`` group index ``[0, num_groups)`` or -1 to exclude
 * \param member_weights Optional host length-``num_members`` non-negative weights within group (nullable)
 * \param num_members Number of entries in the mapping
 * \param group_weights Optional host length-``num_groups`` non-negative group masses (nullable)
 * \param num_groups Number of groups (> 0)
 * \param standardize_members Non-zero to standardize members before averaging within each group
 * \param standardize_groups Non-zero to standardize group means before averaging across groups
 * \param device_id CUDA device ordinal (< 0 infers from device pointers or uses current device)
 * \param[out] out_weights Pre-allocated host length-``n_candidates`` flattened weights
 * \param[out] out_intercept Host pointer receiving flattened intercept
 * \param[out] out_oof_pred Optional length-``n_rows`` blend predictions (CUDA device or host pointer, nullable)
 * \param[out] out_oof_loss Optional host pointer receiving weighted RMSE, NaN without ``y`` (nullable)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleFitGroupBalancedBlendCUDA(
    const double* oof_raw,
    const double* y,
    const double* sample_weight,
    const uint8_t* fold_ids,
    int64_t n_rows,
    int n_candidates,
    const int* member_candidates,
    const int* member_groups,
    const double* member_weights,
    int num_members,
    const double* group_weights,
    int num_groups,
    int standardize_members,
    int standardize_groups,
    int device_id,
    double* out_weights,
    double* out_intercept,
    double* out_oof_pred,
    double* out_oof_loss);

/*!
 * \brief Evaluate Stage-1 screening OOF losses across ``n_models`` candidate families natively in OpenMP C++.
 *
 * \param oof            Row-major float64 OOF predictions: shape ``(n_rows, n_models)`` for scalar tasks
 *                       (``metric_kind`` in ``{0, 1, 2, 3}``) or ``(n_rows, n_models, n_classes)`` for
 *                       multiclass (``metric_kind`` in ``{4, 6}``)
 * \param y              Target labels of length ``n_rows``
 * \param sample_weight  Optional non-negative sample weights of length ``n_rows`` (may be nullptr)
 * \param n_rows         Number of rows (>= 1)
 * \param n_models       Number of candidate families (>= 1)
 * \param n_classes      Number of classes (>= 2 when ``metric_kind`` is 4 or 6, ignored otherwise)
 * \param metric_kind    0 = RMSE, 1 = binary logloss, 2 = ``1 - ROC-AUC``, 3 = ``1 - PR-AUC``, 4 = multiclass logloss,
 *                       5 = binary logloss against soft labels in [0, 1], 6 = multiclass logloss of the class shares
 *                       of forests, which are clipped at 0 and divided by their sum
 * \param sigmoid        Positive logit scale factor for binary tasks (1.0 default)
 * \param num_threads    Number of OpenMP threads (<= 0 uses default)
 * \param[out] out_losses Output Stage-1 OOF losses of length ``n_models`` (non-finite columns receive ``+inf``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleScoreStage1OOF(
    const double* oof,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int n_models,
    int n_classes,
    int metric_kind,
    double sigmoid,
    int num_threads,
    double* out_losses);

/*!
 * \brief Exact tie-averaged column-wise rank normalization to ``[0, 1]`` in OpenMP C++.
 *
 * Each column of the row-major ``(n_rows, n_cols)`` float64 matrix ``X`` is sorted independently
 * in ascending order (with ``-0.0`` canonicalized to ``+0.0``) and assigned tie-averaged
 * normalized ranks ``0.5 * (start + end - 1) / (n_rows - 1)``. Constant columns with
 * ``n_rows >= 2`` receive ``0.5``; single-row inputs (``n_rows == 1``) receive ``0.0``; NaN values
 * are placed after all non-NaN entries in original row order without tie-grouping (matching NumPy
 * mergesort and ``FLC_EnsembleAggregatePredictions``). Safe for in-place execution (``X == out``).
 *
 * \param X           Row-major ``(n_rows, n_cols)`` float64 input matrix (may be nullptr if ``n_rows == 0`` or ``n_cols == 0``)
 * \param n_rows      Number of rows (>= 0)
 * \param n_cols      Number of columns (>= 0)
 * \param num_threads Number of OpenMP threads (<= 0 uses default)
 * \param[out] out    Pre-allocated row-major ``(n_rows, n_cols)`` float64 output buffer
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RankNormalizeCols(
    const double* X,
    int64_t n_rows,
    int n_cols,
    int num_threads,
    double* out);

/*!
 * \brief Evaluate a single OOF prediction vector/matrix loss natively in C++.
 *
 * Supports regression RMSE, binary logloss (both raw logit via numerically stable softplus and
 * probability via ``[1e-15, 1 - 1e-15]`` clipped log), binary exact tie-aware ``1 - ROC-AUC`` and
 * ``1 - PR-AUC``, and multiclass logloss of raw logits (row-wise log-sum-exp over ``(n_rows, num_classes)``)
 * or of the class shares of forests (clipped at 0 and divided by their sum),
 * all with optional non-negative ``sample_weight``. Any non-finite value in ``preds`` (including on
 * zero-weight rows) yields ``+inf`` in ``*out_loss``.
 *
 * \param preds         Row-major float64 predictions: length ``n_rows`` for regression/binary or
 *                      ``(n_rows, num_classes)`` for multiclass raw logits
 * \param y             Target labels of length ``n_rows`` (finite; integer in ``[0, num_classes)`` for multiclass)
 * \param sample_weight Optional non-negative sample weights of length ``n_rows`` with positive sum (may be nullptr)
 * \param n_rows        Number of rows (>= 1)
 * \param num_classes   Number of classes (>= 2 when ``task_kind == 2``, ignored for scalar tasks)
 * \param task_kind     0 = regression, 1 = binary, 2 = multiclass
 * \param is_prob       0 = raw margin / regression value, 1 = probability (binary ``task_kind == 1`` only)
 * \param metric_kind   0 = RMSE, 1 = binary logloss, 2 = ``1 - ROC-AUC``, 3 = ``1 - PR-AUC``, 4 = multiclass logloss,
 *                       5 = binary logloss against soft labels in [0, 1], 6 = multiclass logloss of the class shares
 *                       of forests, which are clipped at 0 and divided by their sum
 * \param[out] out_loss Output scalar loss value
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleEvalOOFLoss(
    const double* preds,
    const double* y,
    const double* sample_weight,
    int64_t n_rows,
    int num_classes,
    int task_kind,
    int is_prob,
    int metric_kind,
    double* out_loss);

/*!
 * \brief Round-robin interleave candidate family positions across structural archetypes, placing deferred items last.
 *
 * Non-deferred items (``is_deferred == nullptr || is_deferred[i] == 0``) are grouped by
 * ``archetype_ids[i]`` in first-seen archetype order and emitted one per bucket per round-robin
 * pass. Deferred items (e.g. slow DART families) are appended afterward in their original order.
 *
 * \param archetype_ids Structural archetype ID per item of length ``n_items`` (may be nullptr if ``n_items == 0``)
 * \param is_deferred   Optional length-``n_items`` byte flag array (non-zero defers item to end; may be nullptr)
 * \param n_items       Number of candidate items (>= 0)
 * \param[out] out_order Pre-allocated length-``n_items`` int32 array receiving permuted item positions
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleInterleaveByArchetype(
    const int32_t* archetype_ids,
    const uint8_t* is_deferred,
    int n_items,
    int32_t* out_order);

/*!
 * \brief Train a homogeneous group of ensemble families across repeated K-fold CV natively in C++/CUDA.
 *
 * Orchestrates repeated-CV tree training for ``num_families`` candidate families sharing a constructed
 * ``Dataset`` (or optional per-fold nested CatCTR ``Dataset``s). Dispatches to
 * ``CUDAEnsembleTrainer::TrainMultiGPU`` (when ``is_cuda != 0``; an error without a usable CUDA device),
 * ``TrainEnsembleCPU`` (when ``is_cuda == 0``), or ``TrainEnsembleFoldMembers``
 * (when ``use_fold_members != 0``, covering multiclass, alternative regression objectives, sparse
 * oblique trees, and linear trees). Handles archetype interleaving under wall-clock deadlines,
 * LPT bucketed packing when unlimited, per-repeat Tomek masks, optional CV-clean Duan smearing for
 * ``log1p`` regression, ``float64`` OOF averaging across completed repeats, abort-incomplete-repeat
 * semantics under ``time_limit_sec``, and leak-free RAII ``BoosterHandle`` cleanup on error.
 *
 * \param train_data                    Constructed parent DatasetHandle (length ``num_data``)
 * \param nested_fold_datasets          Optional array of ``nfold`` per-fold DatasetHandles (may be nullptr)
 * \param num_nested_fold_datasets      Length of ``nested_fold_datasets`` (0 or ``nfold``)
 * \param repeat_use_nested             Optional length-``n_repeats`` byte mask selecting which repeats use nested datasets
 * \param base_parameters               Shared base parameter string (may be nullptr)
 * \param num_families                  Number of candidate families (> 0)
 * \param family_param_overrides        Optional length-``num_families`` array of per-family parameter override strings
 * \param family_spec_indices           Optional length-``num_families`` original spec indices used in RNG seed derivation
 * \param family_num_iterations         Optional length-``num_families`` per-family max iterations (<= 0 inherits default)
 * \param family_early_stopping_rounds  Optional length-``num_families`` per-family ES rounds (< 0 inherits default)
 * \param family_archetype_ids          Optional length-``num_families`` archetype IDs for time-limit interleaving
 * \param family_is_deferred            Optional length-``num_families`` byte flags deferring slow families (e.g. DART)
 * \param family_row_policies           Optional length-``num_families`` ``RowMultPolicy`` ints (fold-member mode supports ``kAll``, ``kFoldMask`` as all rows, ``kSubsample``, ``kBootstrap``; balanced policies return an error)
 * \param family_row_params             Optional length-``num_families`` row policy parameters
 * \param family_row_stochastic         Optional length-``num_families`` row policy stochasticity flags
 * \param family_apply_base_row_mult    Optional length-``num_families`` byte flags enabling ``tomek_keep`` per family
 * \param family_valid_metric_kinds     Optional length-``num_families`` per-family validation metric kinds (< 0 inherits)
 * \param family_feature_masks          Optional row-major ``[num_families, mask_cols]`` uint8 feature mask matrix
 * \param mask_cols                     Number of columns in ``family_feature_masks`` (must equal ``num_total_features``)
 * \param nfold                         Number of CV folds in ``[2, 256]`` (``<= 255`` when CV-clean Tomek exemption is used)
 * \param n_repeats                     Number of CV repeats (>= 1)
 * \param repeated_fold_ids             Row-major ``[n_repeats, num_data]`` uint8 CV fold assignments in ``[0, nfold)``
 * \param num_data                      Number of rows (must equal ``train_data`` rows)
 * \param tomek_keep                    Optional ``[num_tomek_masks, num_data]`` uint8 Tomek keep mask(s)
 * \param tomek_exempt                  Optional ``[num_tomek_masks, num_data]`` uint8 CV-clean Tomek partner-fold masks
 * \param num_tomek_masks               Number of Tomek masks: 0 (none), 1 (shared / rep-0 cache), or ``n_repeats`` (per-repeat)
 * \param tomek_x                       Optional row-major ``[num_data, tomek_num_features]`` float32 numeric matrix for lazy
 *                                      deadline-aware per-repeat CV-clean Tomek mask computation (may be nullptr)
 * \param tomek_num_features            Number of columns in ``tomek_x`` (0 when ``tomek_x == nullptr``)
 * \param tomek_device_type             Device selector for lazy Tomek computation: 0=auto, 1=cpu, 2=cuda
 * \param batch_mode                    ``0`` = ``all_at_once`` (packed), ``1`` = ``by_family``
 * \param is_cuda                       ``1`` = CUDA (an error if unavailable), ``0`` = CPU
 * \param use_fold_members              ``0`` = batched Ensemble trainer, ``1`` = ``TrainEnsembleFoldMembers``
 * \param num_class                     Number of output classes (>= 1; 1 for regression/binary)
 * \param default_num_iterations        Default boosting iterations (> 0)
 * \param default_early_stopping_rounds Default early-stopping rounds (>= 0)
 * \param seed                          Base RNG seed
 * \param base_seed_offset              Additional seed offset (e.g. 0 for main training, 20011 for Stage-1)
 * \param seed_mode                     Seed formula selector: 0=batched, 1=multiclass, 2=fold_members, 3=sparse_oblique
 * \param time_limit_sec                Wall-clock time budget in seconds (0.0 = unlimited)
 * \param min_repeat_remaining_sec      Minimum remaining seconds required to start repeat ``rep_idx > 0``
 * \param apply_duan_smearing           Non-zero to apply CV-clean Duan smearing to ``log1p`` OOF predictions
 * \param y_log                         Required when ``apply_duan_smearing != 0``: length-``num_data`` ``log1p(y)`` labels
 * \param[out] out_boosters             Pre-allocated ``num_families * n_repeats * nfold`` BoosterHandle array;
 *                                      family ``p`` occupies ``[p * n_repeats * nfold, +out_family_num_boosters[p])``
 * \param[out] out_best_iterations      Optional ``num_families * n_repeats * nfold`` int array of best iterations
 * \param[out] out_family_num_boosters  Optional length-``num_families`` int array of produced booster counts per family
 * \param[out] out_oof_preds            Optional row-major ``[num_data, num_families, num_class]`` float64 OOF buffer
 * \param out_oof_preds_cap             Element capacity of ``out_oof_preds`` (>= ``num_data * num_families * num_class``)
 * \param[out] out_completed_reps       Optional int receiving count of completed CV repeats
 * \param[out] out_time_limit_reached   Optional int set to 1 if any wall-clock deadline triggered, else 0
 * \param[out] out_family_train_s       Optional length-``num_families`` double array of per-family training seconds
 * \param[out] out_family_trees_trained Optional length-``num_families`` int64 array of total trees trained
 * \param[out] out_family_effective_trees Optional length-``num_families`` int64 array of effective (early-stopped) trees
 * \param[out] out_family_peak_vram_mb  Optional length-``num_families`` double array of peak GPU VRAM in MiB
 * \param[out] out_batch_wall_s         Optional double receiving accumulated batched wall time in seconds
 * \param[out] out_duan_params          Optional ``[num_families, n_repeats, 3]`` double array of ``(smear, z_lo, z_hi)``
 * \param[out] out_duan_counts          Optional length-``num_families`` int array of valid Duan repeat counts
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainGroup(
    DatasetHandle train_data,
    const DatasetHandle* nested_fold_datasets,
    int num_nested_fold_datasets,
    const uint8_t* repeat_use_nested,
    const char* base_parameters,
    int num_families,
    const char* const* family_param_overrides,
    const int* family_spec_indices,
    const int* family_num_iterations,
    const int* family_early_stopping_rounds,
    const int32_t* family_archetype_ids,
    const uint8_t* family_is_deferred,
    const int* family_row_policies,
    const double* family_row_params,
    const int* family_row_stochastic,
    const uint8_t* family_apply_base_row_mult,
    const int* family_valid_metric_kinds,
    const uint8_t* family_feature_masks,
    int mask_cols,
    int nfold,
    int n_repeats,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    int num_tomek_masks,
    const float* tomek_x,
    int32_t tomek_num_features,
    int tomek_device_type,
    int batch_mode,
    int is_cuda,
    int use_fold_members,
    int num_class,
    int default_num_iterations,
    int default_early_stopping_rounds,
    int seed,
    int base_seed_offset,
    int seed_mode,
    double time_limit_sec,
    double min_repeat_remaining_sec,
    int apply_duan_smearing,
    const double* y_log,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_family_num_boosters,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    int* out_completed_reps,
    int* out_time_limit_reached,
    double* out_family_train_s,
    int64_t* out_family_trees_trained,
    int64_t* out_family_effective_trees,
    double* out_family_peak_vram_mb,
    double* out_batch_wall_s,
    double* out_duan_params,
    int* out_duan_counts);

/*!
 * \brief ``FLC_EnsembleTrainGroup`` with an optional target transform per regression family.
 *
 * A family with a transform is fitted with L2 on the transformed ``Dataset`` label. Its out-of-fold
 * predictions are then calibrated against the original label, separately for every repeat, as in
 * ``FLC_EnsembleCalibrateTransformedOOF`` (using the ``Dataset`` weights), and the calibration fitted on
 * all out-of-fold rows is folded into the leaf values. ``out_oof_preds`` and ``out_boosters`` are
 * therefore in original target units, and the boosters can be merged, saved and exported like any
 * other regression model.
 *
 * Families with a transform need ``objective=regression`` without ``reg_sqrt`` or ``linear_tree``,
 * ``num_class == 1``, no Duan smearing and no Tomek masks. The labels of ``train_data`` and of the
 * nested Datasets are replaced during the call and restored before it returns, also on failure:
 * do not use these Datasets from another thread meanwhile. ``time_limit_sec`` covers the whole call
 * and is shared by the distinct transforms.
 *
 * \param train_data                    Constructed parent DatasetHandle (length ``num_data``)
 * \param nested_fold_datasets          Optional array of ``nfold`` per-fold DatasetHandles (may be nullptr)
 * \param num_nested_fold_datasets      Length of ``nested_fold_datasets`` (0 or ``nfold``)
 * \param repeat_use_nested             Optional length-``n_repeats`` byte mask selecting which repeats use nested datasets
 * \param base_parameters               Shared base parameter string (may be nullptr)
 * \param num_families                  Number of candidate families (> 0)
 * \param family_param_overrides        Optional length-``num_families`` array of per-family parameter override strings
 * \param family_spec_indices           Optional length-``num_families`` original spec indices used in RNG seed derivation
 * \param family_num_iterations         Optional length-``num_families`` per-family max iterations (<= 0 inherits default)
 * \param family_early_stopping_rounds  Optional length-``num_families`` per-family ES rounds (< 0 inherits default)
 * \param family_archetype_ids          Optional length-``num_families`` archetype IDs for time-limit interleaving
 * \param family_is_deferred            Optional length-``num_families`` byte flags deferring slow families (e.g. DART)
 * \param family_row_policies           Optional length-``num_families`` ``RowMultPolicy`` ints (fold-member mode supports ``kAll``, ``kFoldMask`` as all rows, ``kSubsample``, ``kBootstrap``; balanced policies return an error)
 * \param family_row_params             Optional length-``num_families`` row policy parameters
 * \param family_row_stochastic         Optional length-``num_families`` row policy stochasticity flags
 * \param family_apply_base_row_mult    Optional length-``num_families`` byte flags enabling ``tomek_keep`` per family
 * \param family_valid_metric_kinds     Optional length-``num_families`` per-family validation metric kinds (< 0 inherits)
 * \param family_feature_masks          Optional row-major ``[num_families, mask_cols]`` uint8 feature mask matrix
 * \param mask_cols                     Number of columns in ``family_feature_masks`` (must equal ``num_total_features``)
 * \param nfold                         Number of CV folds in ``[2, 256]`` (``<= 255`` when CV-clean Tomek exemption is used)
 * \param n_repeats                     Number of CV repeats (>= 1)
 * \param repeated_fold_ids             Row-major ``[n_repeats, num_data]`` uint8 CV fold assignments in ``[0, nfold)``
 * \param num_data                      Number of rows (must equal ``train_data`` rows)
 * \param tomek_keep                    Optional ``[num_tomek_masks, num_data]`` uint8 Tomek keep mask(s)
 * \param tomek_exempt                  Optional ``[num_tomek_masks, num_data]`` uint8 CV-clean Tomek partner-fold masks
 * \param num_tomek_masks               Number of Tomek masks: 0 (none), 1 (shared / rep-0 cache), or ``n_repeats`` (per-repeat)
 * \param tomek_x                       Optional row-major ``[num_data, tomek_num_features]`` float32 numeric matrix for lazy
 *                                      deadline-aware per-repeat CV-clean Tomek mask computation (may be nullptr)
 * \param tomek_num_features            Number of columns in ``tomek_x`` (0 when ``tomek_x == nullptr``)
 * \param tomek_device_type             Device selector for lazy Tomek computation: 0=auto, 1=cpu, 2=cuda
 * \param batch_mode                    ``0`` = ``all_at_once`` (packed), ``1`` = ``by_family``
 * \param is_cuda                       ``1`` = CUDA (an error if unavailable), ``0`` = CPU
 * \param use_fold_members              ``0`` = batched Ensemble trainer, ``1`` = ``TrainEnsembleFoldMembers``
 * \param num_class                     Number of output classes (>= 1; 1 for regression/binary)
 * \param default_num_iterations        Default boosting iterations (> 0)
 * \param default_early_stopping_rounds Default early-stopping rounds (>= 0)
 * \param seed                          Base RNG seed
 * \param base_seed_offset              Additional seed offset (e.g. 0 for main training, 20011 for Stage-1)
 * \param seed_mode                     Seed formula selector: 0=batched, 1=multiclass, 2=fold_members, 3=sparse_oblique
 * \param time_limit_sec                Wall-clock time budget in seconds (0.0 = unlimited)
 * \param min_repeat_remaining_sec      Minimum remaining seconds required to start repeat ``rep_idx > 0``
 * \param apply_duan_smearing           Non-zero to apply CV-clean Duan smearing to ``log1p`` OOF predictions
 * \param y_log                         Required when ``apply_duan_smearing != 0``: length-``num_data`` ``log1p(y)`` labels
 * \param[out] out_boosters             Pre-allocated ``num_families * n_repeats * nfold`` BoosterHandle array;
 *                                      family ``p`` occupies ``[p * n_repeats * nfold, +out_family_num_boosters[p])``
 * \param[out] out_best_iterations      Optional ``num_families * n_repeats * nfold`` int array of best iterations
 * \param[out] out_family_num_boosters  Optional length-``num_families`` int array of produced booster counts per family
 * \param[out] out_oof_preds            Optional row-major ``[num_data, num_families, num_class]`` float64 OOF buffer
 * \param out_oof_preds_cap             Element capacity of ``out_oof_preds`` (>= ``num_data * num_families * num_class``)
 * \param[out] out_completed_reps       Optional int receiving count of completed CV repeats
 * \param[out] out_time_limit_reached   Optional int set to 1 if any wall-clock deadline triggered, else 0
 * \param[out] out_family_train_s       Optional length-``num_families`` double array of per-family training seconds
 * \param[out] out_family_trees_trained Optional length-``num_families`` int64 array of total trees trained
 * \param[out] out_family_effective_trees Optional length-``num_families`` int64 array of effective (early-stopped) trees
 * \param[out] out_family_peak_vram_mb  Optional length-``num_families`` double array of peak GPU VRAM in MiB
 * \param[out] out_batch_wall_s         Optional double receiving accumulated batched wall time in seconds
 * \param[out] out_duan_params          Optional ``[num_families, n_repeats, 3]`` double array of ``(smear, z_lo, z_hi)``
 * \param[out] out_duan_counts          Optional length-``num_families`` int array of valid Duan repeat counts
 * \param family_target_transforms       Optional length-``num_families`` array of ``"asinh"``, ``"clip"``,
 *                                       ``"clip_excess"``, or ``""`` / nullptr for no transform (may be nullptr).
 *                                       A ``"clip_excess"`` family trains two models per fold, on the clipped target
 *                                       and on the excess, each with the full number of iterations. It returns one
 *                                       Booster per fold with the trees of both, the ones up to their best iterations
 *                                       first, and its best iteration, training time and tree counts cover both
 * \param family_target_transform_params Row-major ``[num_families, 2]`` parameters: ``{scale, unused}``, ``{lo, hi}`` or
 *                                       ``{threshold, unused}`` (may be nullptr when no family has a transform)
 * \param[out] out_target_calibrations   Optional ``[num_families, n_repeats, 2]`` array of ``(slope, intercept)``,
 *                                       always ``(1, 0)`` for ``"clip_excess"``; entries of repeats or families without a calibration are not written
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainGroupEx(
    DatasetHandle train_data,
    const DatasetHandle* nested_fold_datasets,
    int num_nested_fold_datasets,
    const uint8_t* repeat_use_nested,
    const char* base_parameters,
    int num_families,
    const char* const* family_param_overrides,
    const int* family_spec_indices,
    const int* family_num_iterations,
    const int* family_early_stopping_rounds,
    const int32_t* family_archetype_ids,
    const uint8_t* family_is_deferred,
    const int* family_row_policies,
    const double* family_row_params,
    const int* family_row_stochastic,
    const uint8_t* family_apply_base_row_mult,
    const int* family_valid_metric_kinds,
    const uint8_t* family_feature_masks,
    int mask_cols,
    int nfold,
    int n_repeats,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    int num_tomek_masks,
    const float* tomek_x,
    int32_t tomek_num_features,
    int tomek_device_type,
    int batch_mode,
    int is_cuda,
    int use_fold_members,
    int num_class,
    int default_num_iterations,
    int default_early_stopping_rounds,
    int seed,
    int base_seed_offset,
    int seed_mode,
    double time_limit_sec,
    double min_repeat_remaining_sec,
    int apply_duan_smearing,
    const double* y_log,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_family_num_boosters,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    int* out_completed_reps,
    int* out_time_limit_reached,
    double* out_family_train_s,
    int64_t* out_family_trees_trained,
    int64_t* out_family_effective_trees,
    double* out_family_peak_vram_mb,
    double* out_batch_wall_s,
    double* out_duan_params,
    int* out_duan_counts,
    const char* const* family_target_transforms,
    const double* family_target_transform_params,
    double* out_target_calibrations);

/*!
 * \brief ``FLC_EnsembleTrainGroupEx`` with an optional ``out_member_trees_trained`` output reporting
 *        the pre-truncation number of trees trained for each fold booster (used by time-limit pruning
 *        when rescaled fold models end at their best iteration).
 *
 * \param train_data                    Constructed parent DatasetHandle
 * \param nested_fold_datasets          Optional array of ``nfold`` per-fold DatasetHandles (may be nullptr)
 * \param num_nested_fold_datasets      Length of ``nested_fold_datasets`` (0 or ``nfold``)
 * \param repeat_use_nested             Optional length-``n_repeats`` byte mask selecting which repeats use nested datasets
 * \param base_parameters               Shared base parameter string (may be nullptr)
 * \param num_families                  Number of candidate families (> 0)
 * \param family_param_overrides        Optional length-``num_families`` array of per-family parameter override strings
 * \param family_spec_indices           Optional length-``num_families`` original spec indices used in RNG seed derivation
 * \param family_num_iterations         Optional length-``num_families`` per-family max iterations (<= 0 inherits default)
 * \param family_early_stopping_rounds  Optional length-``num_families`` per-family ES rounds (< 0 inherits default)
 * \param family_archetype_ids          Optional length-``num_families`` archetype IDs for time-limit interleaving
 * \param family_is_deferred            Optional length-``num_families`` byte flags deferring slow families (e.g. DART)
 * \param family_row_policies           Optional length-``num_families`` ``RowMultPolicy`` ints (fold-member mode supports ``kAll``, ``kFoldMask`` as all rows, ``kSubsample``, ``kBootstrap``; balanced policies return an error)
 * \param family_row_params             Optional length-``num_families`` row policy parameters
 * \param family_row_stochastic         Optional length-``num_families`` row policy stochasticity flags
 * \param family_apply_base_row_mult    Optional length-``num_families`` byte flags enabling ``tomek_keep`` per family
 * \param family_valid_metric_kinds     Optional length-``num_families`` per-family validation metric kinds (< 0 inherits)
 * \param family_feature_masks          Optional row-major ``[num_families, mask_cols]`` uint8 feature mask matrix
 * \param mask_cols                     Number of columns in ``family_feature_masks`` (must equal ``num_total_features``)
 * \param nfold                         Number of CV folds in ``[2, 256]`` (``<= 255`` when CV-clean Tomek exemption is used)
 * \param n_repeats                     Number of CV repeats (>= 1)
 * \param repeated_fold_ids             Row-major ``[n_repeats, num_data]`` uint8 CV fold assignments in ``[0, nfold)``
 * \param num_data                      Number of rows (must equal ``train_data`` rows)
 * \param tomek_keep                    Optional ``[num_tomek_masks, num_data]`` uint8 Tomek keep mask(s)
 * \param tomek_exempt                  Optional ``[num_tomek_masks, num_data]`` uint8 CV-clean Tomek partner-fold masks
 * \param num_tomek_masks               Number of Tomek masks: 0 (none), 1 (shared / rep-0 cache), or ``n_repeats`` (per-repeat)
 * \param tomek_x                       Optional row-major ``[num_data, tomek_num_features]`` float32 numeric matrix for lazy
 *                                      deadline-aware per-repeat CV-clean Tomek mask computation (may be nullptr)
 * \param tomek_num_features            Number of columns in ``tomek_x`` (0 when ``tomek_x == nullptr``)
 * \param tomek_device_type             Device selector for lazy Tomek computation: 0=auto, 1=cpu, 2=cuda
 * \param batch_mode                    ``0`` = ``all_at_once`` (packed), ``1`` = ``by_family``
 * \param is_cuda                       ``1`` = CUDA (an error if unavailable), ``0`` = CPU
 * \param use_fold_members              ``0`` = batched Ensemble trainer, ``1`` = ``TrainEnsembleFoldMembers``
 * \param num_class                     Number of output classes (>= 1; 1 for regression/binary)
 * \param default_num_iterations        Default boosting iterations (> 0)
 * \param default_early_stopping_rounds Default early-stopping rounds (>= 0)
 * \param seed                          Base RNG seed
 * \param base_seed_offset              Additional seed offset (e.g. 0 for main training, 20011 for Stage-1)
 * \param seed_mode                     Seed formula selector: 0=batched, 1=multiclass, 2=fold_members, 3=sparse_oblique
 * \param time_limit_sec                Wall-clock time budget in seconds (0.0 = unlimited)
 * \param min_repeat_remaining_sec      Minimum remaining seconds required to start repeat ``rep_idx > 0``
 * \param apply_duan_smearing           Non-zero to apply CV-clean Duan smearing to ``log1p`` OOF predictions
 * \param y_log                         Required when ``apply_duan_smearing != 0``: length-``num_data`` ``log1p(y)`` labels
 * \param[out] out_boosters             Pre-allocated ``num_families * n_repeats * nfold`` BoosterHandle array;
 *                                      family ``p`` occupies ``[p * n_repeats * nfold, +out_family_num_boosters[p])``
 * \param[out] out_best_iterations      Optional ``num_families * n_repeats * nfold`` int array of best iterations
 * \param[out] out_family_num_boosters  Optional length-``num_families`` int array of produced booster counts per family
 * \param[out] out_oof_preds            Optional row-major ``[num_data, num_families, num_class]`` float64 OOF buffer
 * \param out_oof_preds_cap             Element capacity of ``out_oof_preds`` (>= ``num_data * num_families * num_class``)
 * \param[out] out_completed_reps       Optional int receiving count of completed CV repeats
 * \param[out] out_time_limit_reached   Optional int set to 1 if any wall-clock deadline triggered, else 0
 * \param[out] out_family_train_s       Optional length-``num_families`` double array of per-family training seconds
 * \param[out] out_family_trees_trained Optional length-``num_families`` int64 array of total trees trained
 * \param[out] out_family_effective_trees Optional length-``num_families`` int64 array of effective (early-stopped) trees
 * \param[out] out_family_peak_vram_mb  Optional length-``num_families`` double array of peak GPU VRAM in MiB
 * \param[out] out_batch_wall_s         Optional double receiving accumulated batched wall time in seconds
 * \param[out] out_duan_params          Optional ``[num_families, n_repeats, 3]`` double array of ``(smear, z_lo, z_hi)``
 * \param[out] out_duan_counts          Optional length-``num_families`` int array of valid Duan repeat counts
 * \param family_target_transforms      Optional length-``num_families`` array of ``"asinh"``, ``"clip"``,
 *                                      ``"clip_excess"``, or ``""`` / nullptr for no transform (may be nullptr)
 * \param family_target_transform_params Row-major ``[num_families, 2]`` transform parameters (may be nullptr)
 * \param[out] out_target_calibrations  Optional ``[num_families, n_repeats, 2]`` array of ``(slope, intercept)``
 * \param[out] out_member_trees_trained Optional ``num_families * n_repeats * nfold`` int array with the same
 *                                      layout as ``out_boosters``, receiving the pre-truncation trained tree count
 *                                      (trees, not iterations; multiclass counts every class) of each produced fold
 *                                      booster; unused slots are zeroed
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleTrainGroupEx2(
    DatasetHandle train_data,
    const DatasetHandle* nested_fold_datasets,
    int num_nested_fold_datasets,
    const uint8_t* repeat_use_nested,
    const char* base_parameters,
    int num_families,
    const char* const* family_param_overrides,
    const int* family_spec_indices,
    const int* family_num_iterations,
    const int* family_early_stopping_rounds,
    const int32_t* family_archetype_ids,
    const uint8_t* family_is_deferred,
    const int* family_row_policies,
    const double* family_row_params,
    const int* family_row_stochastic,
    const uint8_t* family_apply_base_row_mult,
    const int* family_valid_metric_kinds,
    const uint8_t* family_feature_masks,
    int mask_cols,
    int nfold,
    int n_repeats,
    const uint8_t* repeated_fold_ids,
    int64_t num_data,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    int num_tomek_masks,
    const float* tomek_x,
    int32_t tomek_num_features,
    int tomek_device_type,
    int batch_mode,
    int is_cuda,
    int use_fold_members,
    int num_class,
    int default_num_iterations,
    int default_early_stopping_rounds,
    int seed,
    int base_seed_offset,
    int seed_mode,
    double time_limit_sec,
    double min_repeat_remaining_sec,
    int apply_duan_smearing,
    const double* y_log,
    BoosterHandle* out_boosters,
    int* out_best_iterations,
    int* out_family_num_boosters,
    double* out_oof_preds,
    int64_t out_oof_preds_cap,
    int* out_completed_reps,
    int* out_time_limit_reached,
    double* out_family_train_s,
    int64_t* out_family_trees_trained,
    int64_t* out_family_effective_trees,
    double* out_family_peak_vram_mb,
    double* out_batch_wall_s,
    double* out_duan_params,
    int* out_duan_counts,
    const char* const* family_target_transforms,
    const double* family_target_transform_params,
    double* out_target_calibrations,
    int* out_member_trees_trained);

/*!
 * \brief Run Stage-1 successive-halving pilot training, OOF scoring, and diverse top-K family promotion natively.
 *
 * Applies per-family Stage-1 iteration/early-stopping caps (including RF/DART half-budget and ASL
 * cap), trains all ``num_families`` pilot candidates in C++/CUDA without exporting pilot boosters,
 * evaluates pilot OOF losses via ``FLC_EnsembleScoreStage1OOF`` (marking incomplete/zero-tree
 * families as ``+inf`` under an active deadline), and selects surviving candidates via
 * ``FLC_EnsembleSelectDiverseTopK``.
 *
 * \param train_data                    Constructed parent DatasetHandle
 * \param nested_fold_datasets          Optional array of ``nfold`` per-fold DatasetHandles (may be nullptr)
 * \param num_nested_fold_datasets      Length of ``nested_fold_datasets`` (0 or ``nfold``)
 * \param base_parameters               Shared base parameter string (may be nullptr)
 * \param num_families                  Number of candidate families (> 0)
 * \param family_param_overrides        Optional length-``num_families`` array of per-family parameter overrides
 * \param family_spec_indices           Optional length-``num_families`` original spec indices for RNG seeds
 * \param family_num_iterations         Optional length-``num_families`` uncapped family iteration limits (<= 0 inherits)
 * \param family_early_stopping_rounds  Optional length-``num_families`` uncapped family ES rounds (< 0 inherits)
 * \param family_archetype_ids          Optional length-``num_families`` structural archetype IDs
 * \param family_is_deferred            Optional length-``num_families`` byte flags deferring slow families
 * \param family_row_policies           Optional length-``num_families`` ``RowMultPolicy`` ints (fold-member mode supports ``kAll``, ``kFoldMask`` as all rows, ``kSubsample``, ``kBootstrap``; balanced policies return an error)
 * \param family_row_params             Optional length-``num_families`` row policy parameters
 * \param family_row_stochastic         Optional length-``num_families`` row policy stochasticity flags
 * \param family_apply_base_row_mult    Optional length-``num_families`` byte flags enabling Tomek mask per family
 * \param family_valid_metric_kinds     Optional length-``num_families`` validation metric kinds (< 0 inherits)
 * \param family_feature_masks          Optional row-major ``[num_families, mask_cols]`` uint8 feature masks
 * \param mask_cols                     Number of columns in ``family_feature_masks``
 * \param nfold                         Number of Stage-1 CV folds in ``[2, 255]``
 * \param fold_ids                      Length-``num_data`` uint8 Stage-1 fold assignments
 * \param num_data                      Number of rows
 * \param y_true                        Length-``num_data`` float64 ground-truth labels for OOF scoring
 * \param tomek_keep                    Optional length-``num_data`` uint8 Tomek keep mask
 * \param tomek_exempt                  Optional length-``num_data`` uint8 CV-clean Tomek partner-fold mask
 * \param batch_mode                    ``0`` = ``all_at_once``, ``1`` = ``by_family``
 * \param is_cuda                       ``1`` = CUDA (an error if unavailable), ``0`` = CPU
 * \param use_fold_members              ``0`` = batched Ensemble trainer, ``1`` = ``TrainEnsembleFoldMembers``
 * \param num_class                     Number of classes (>= 1)
 * \param default_num_iterations        Ensemble default uncapped iterations (> 0)
 * \param default_early_stopping_rounds Ensemble default uncapped ES rounds (>= 0)
 * \param stage1_rounds                 Stage-1 pilot iteration cap (> 0)
 * \param stage1_early_stopping         Stage-1 pilot early-stopping cap (>= 0)
 * \param seed                          Base RNG seed
 * \param seed_offset                   Stage-1 seed offset (typically 20011)
 * \param seed_mode                     Seed formula selector: 0=batched, 1=multiclass, 2=fold_members, 3=sparse_oblique
 * \param time_limit_sec                Stage-1 wall-clock time budget in seconds (0.0 = unlimited)
 * \param stage1_metric_kind            OOF metric kind matching ``FLC_EnsembleScoreStage1OOF`` (0..6)
 * \param sigmoid                       Sigmoid scale for binary scoring (> 0)
 * \param top_k                         Maximum number of families to promote (>= 1)
 * \param min_per_archetype             Minimum guaranteed promoted families per archetype (>= 0)
 * \param num_threads                   OpenMP threads for OOF scoring (0 = default)
 * \param[out] out_pilot_losses         Optional length-``num_families`` double array of Stage-1 pilot losses
 * \param[out] out_selected_indices     Pre-allocated length-``min(top_k, num_families)`` int32 array of promoted indices
 * \param[out] out_num_selected         Number of promoted families written to ``out_selected_indices`` (0 if all non-finite)
 * \param[out] out_wall_s               Optional double receiving total Stage-1 wall time in seconds
 * \param[out] out_time_limit_reached   Optional int set to 1 if the Stage-1 deadline triggered, else 0
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleRunStage1Halving(
    DatasetHandle train_data,
    const DatasetHandle* nested_fold_datasets,
    int num_nested_fold_datasets,
    const char* base_parameters,
    int num_families,
    const char* const* family_param_overrides,
    const int* family_spec_indices,
    const int* family_num_iterations,
    const int* family_early_stopping_rounds,
    const int32_t* family_archetype_ids,
    const uint8_t* family_is_deferred,
    const int* family_row_policies,
    const double* family_row_params,
    const int* family_row_stochastic,
    const uint8_t* family_apply_base_row_mult,
    const int* family_valid_metric_kinds,
    const uint8_t* family_feature_masks,
    int mask_cols,
    int nfold,
    const uint8_t* fold_ids,
    int64_t num_data,
    const double* y_true,
    const uint8_t* tomek_keep,
    const uint8_t* tomek_exempt,
    int batch_mode,
    int is_cuda,
    int use_fold_members,
    int num_class,
    int default_num_iterations,
    int default_early_stopping_rounds,
    int stage1_rounds,
    int stage1_early_stopping,
    int seed,
    int seed_offset,
    int seed_mode,
    double time_limit_sec,
    int stage1_metric_kind,
    double sigmoid,
    int top_k,
    int min_per_archetype,
    int num_threads,
    double* out_pilot_losses,
    int32_t* out_selected_indices,
    int* out_num_selected,
    double* out_wall_s,
    int* out_time_limit_reached);

/*!
 * \brief Prune incomplete, zero-tree, imbalanced-fold, or non-finite-OOF families and compact the OOF tensor.
 *
 * Identifies valid families after a wall-clock ``time_limit`` run: a family must have entirely finite
 * OOF entries, and tree families (``is_non_tree == nullptr || is_non_tree[si] == 0``) must have at
 * least ``nfold`` boosters all with ``> 0`` trees. Families whose minimum booster tree count is at
 * least ``max(1, floor(min_median_ratio * median_trees))`` are preferred; if none qualify, all
 * complete finite families are kept. When ``out_oof_compacted != nullptr``, compacts surviving columns
 * in ``float64`` for both scalar ``[n_rows, n_families]`` (``num_classes == 1``) and multiclass
 * ``[n_rows, n_families, num_classes]`` layouts (supports in-place ``out_oof_compacted == oof_raw``).
 *
 * \param oof_raw                Row-major float64 OOF tensor of shape ``[n_rows, n_families, num_classes]``
 * \param n_rows                 Number of rows (>= 0)
 * \param n_families             Number of candidate families (>= 0)
 * \param num_classes            Number of classes per family (>= 1; 1 for scalar)
 * \param nfold                  Minimum required boosters per tree family (>= 1)
 * \param is_non_tree            Optional length-``n_families`` byte flags (1 = non-tree e.g. RFF/Neural, 0 = tree)
 * \param family_booster_offsets CSR offsets of length ``n_families + 1`` into ``booster_tree_counts`` (required if any tree family)
 * \param booster_tree_counts    Length-``family_booster_offsets[n_families]`` int array of per-booster tree counts
 *                               (for families trained with ``model_shrink_rate`` or ``nesterov``, pass
 *                               ``out_member_trees_trained`` from ``FLC_EnsembleTrainGroupEx2`` rather than the
 *                               truncated model's ``NumberOfTotalModel``)
 * \param min_median_ratio       Minimum fold tree-count ratio vs. median in ``[0.0, 1.0]`` (typically 0.25)
 * \param num_threads            OpenMP thread count (0 = default)
 * \param[out] out_kept_indices  Pre-allocated length-``n_families`` int32 array receiving surviving family indices
 * \param[out] out_num_kept      Number of surviving families written to ``out_kept_indices``
 * \param[out] out_oof_compacted Optional float64 buffer receiving compacted ``[n_rows, *out_num_kept, num_classes]`` OOF
 *                               (may equal ``oof_raw`` for in-place compaction, or be non-overlapping, or nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsemblePruneIncompleteFamilies(
    const double* oof_raw,
    int64_t n_rows,
    int n_families,
    int num_classes,
    int nfold,
    const uint8_t* is_non_tree,
    const int* family_booster_offsets,
    const int* booster_tree_counts,
    double min_median_ratio,
    int num_threads,
    int32_t* out_kept_indices,
    int* out_num_kept,
    double* out_oof_compacted);

/*! \brief Per-spec input flag bits for ``FLC_EnsembleClassifySpecs``. */
#define C_API_ENSEMBLE_SPEC_IN_OBLIQUE              (1u << 0)  /*!< Spec uses ObliquePool projections */
#define C_API_ENSEMBLE_SPEC_IN_HAS_ROWS             (1u << 1)  /*!< Spec uses custom row resampling policy */
#define C_API_ENSEMBLE_SPEC_IN_TOMEK                (1u << 2)  /*!< Spec uses Tomek-link cleaning */
#define C_API_ENSEMBLE_SPEC_IN_SPARSE_PRUNED        (1u << 3)  /*!< Spec uses sparse feature pruning */
#define C_API_ENSEMBLE_SPEC_IN_MASK_INTERACTIONS    (1u << 4)  /*!< Spec masks FeaturePool pairwise interactions */
#define C_API_ENSEMBLE_SPEC_IN_HAS_TARGET_TRANSFORM (1u << 5)  /*!< Spec sets a target_transform */
#define C_API_ENSEMBLE_SPEC_IN_LOG1P                (1u << 6)  /*!< Spec uses target_transform="log1p" */
#define C_API_ENSEMBLE_SPEC_IN_SIGNED_MAGNITUDE      (1u << 7)  /*!< Spec is a two-model signed magnitude candidate */

/*! \brief Per-spec output classification flag bits for ``FLC_EnsembleClassifySpecs``. */
#define C_API_ENSEMBLE_SPEC_OUT_IS_LINEAR             (1u << 0)   /*!< Effective linear_tree=true */
#define C_API_ENSEMBLE_SPEC_OUT_IS_SPARSE_OBLIQUE     (1u << 1)   /*!< Effective split_axis in sparse_oblique aliases */
#define C_API_ENSEMBLE_SPEC_OUT_HAS_ALT_REG_OBJ       (1u << 2)   /*!< Regression spec overrides objective away from base */
#define C_API_ENSEMBLE_SPEC_OUT_LINEAR_SPLIT_GAIN     (1u << 3)   /*!< Spec sets linear_split_gain=true (GBDT-PL) */
#define C_API_ENSEMBLE_SPEC_OUT_IS_OBLIVIOUS          (1u << 4)   /*!< Spec sets tree_growth=oblivious */
#define C_API_ENSEMBLE_SPEC_OUT_HAS_RF_BREIMAN_LEAVES (1u << 5)   /*!< Spec sets rf_breiman_leaves=true */
#define C_API_ENSEMBLE_SPEC_OUT_FILTER_GBDT_PL        (1u << 6)   /*!< Drop GBDT-PL spec due to base_params incompatibility */
#define C_API_ENSEMBLE_SPEC_OUT_FILTER_OBLIVIOUS      (1u << 7)   /*!< Drop oblivious spec due to base_params incompatibility */
#define C_API_ENSEMBLE_SPEC_OUT_GROUP_LOG1P           (1u << 8)   /*!< Assigned to log1p regression training group */
#define C_API_ENSEMBLE_SPEC_OUT_GROUP_LINEAR          (1u << 9)   /*!< Assigned to linear-tree training group */
#define C_API_ENSEMBLE_SPEC_OUT_GROUP_SPARSE_OBLIQUE  (1u << 10)  /*!< Assigned to sparse-oblique training group */
#define C_API_ENSEMBLE_SPEC_OUT_GROUP_ALT_OBJ         (1u << 11)  /*!< Assigned to alt-objective regression training group */
#define C_API_ENSEMBLE_SPEC_OUT_GROUP_NON_LINEAR      (1u << 12)  /*!< Assigned to standard non-linear training group */
#define C_API_ENSEMBLE_SPEC_OUT_SIGMOID_MISMATCH      (1u << 13)  /*!< Spec sigmoid differs from base_params sigmoid */
#define C_API_ENSEMBLE_SPEC_OUT_LOG1P_INVALID_REG_SQRT (1u << 14) /*!< Spec or base enables reg_sqrt with a target transform */
#define C_API_ENSEMBLE_SPEC_OUT_LOG1P_INVALID_OBJ     (1u << 15)  /*!< Spec sets non-L2 regression objective with a target transform */
#define C_API_ENSEMBLE_SPEC_OUT_GROUP_TRANSFORMED     (1u << 16)  /*!< Assigned to the calibrated target-transform (asinh, clip) group */
#define C_API_ENSEMBLE_SPEC_OUT_GROUP_SIGNED_MAGNITUDE (1u << 17)  /*!< Assigned to the signed magnitude group */
#define C_API_ENSEMBLE_SPEC_OUT_UNSUPPORTED_PARAM   (1u << 18)  /*!< Spec or base sets a parameter that its target transform or signed magnitude group refuses */

/*! \brief Base-params compatibility flag bits returned in ``*out_compat_flags`` of ``FLC_EnsembleClassifySpecs``. */
#define C_API_ENSEMBLE_COMPAT_DISALLOW_GBDT_PL        (1u << 0)  /*!< base_params disallow linear_split_gain=true */
#define C_API_ENSEMBLE_COMPAT_DISALLOW_SPARSE_OBLIQUE (1u << 1)  /*!< base_params disallow split_axis=sparse_oblique */
#define C_API_ENSEMBLE_COMPAT_DISALLOW_OBLIVIOUS      (1u << 2)  /*!< base_params disallow tree_growth=oblivious */
#define C_API_ENSEMBLE_COMPAT_HAS_MONOTONE_CONSTRAINTS (1u << 3) /*!< base_params set monotone_constraints */
#define C_API_ENSEMBLE_COMPAT_HAS_FIXED_WIDTH_PARAMS  (1u << 4)  /*!< base_params set column-indexed constraints */

/*! \brief Canonical boosting kind enum values returned in ``out_boosting_kinds`` of ``FLC_EnsembleClassifySpecs``. */
#define C_API_ENSEMBLE_BOOSTING_GBDT  0  /*!< gbdt / gbrt */
#define C_API_ENSEMBLE_BOOSTING_DART  1  /*!< dart */
#define C_API_ENSEMBLE_BOOSTING_RF    2  /*!< rf / random_forest */
#define C_API_ENSEMBLE_BOOSTING_GOSS  3  /*!< goss */
#define C_API_ENSEMBLE_BOOSTING_OTHER 4  /*!< unrecognized / custom boosting string */

/*! \brief Per-spec mask flag bits for ``FLC_EnsembleBuildSpecFeatureMasks``. */
#define C_API_ENSEMBLE_MASK_IS_OBLIQUE        (1u << 0)  /*!< Spec uses ObliquePool projections */
#define C_API_ENSEMBLE_MASK_IS_SPARSE_PRUNED  (1u << 1)  /*!< Overlay sparse_mask onto raw columns */
#define C_API_ENSEMBLE_MASK_IS_NO_INTERACTION (1u << 2)  /*!< Mask FeaturePool pairwise interactions if >=1 col remains */
#define C_API_ENSEMBLE_MASK_IS_SPARSE_OBLIQUE (1u << 3)  /*!< Mask oblique projections and pairwise interactions */
#define C_API_ENSEMBLE_MASK_IS_LINEAR         (1u << 4)  /*!< Mask oblique, interactions, and GroupBy stride-5 ratio col */
#define C_API_ENSEMBLE_MASK_IS_LOG1P          (1u << 5)  /*!< Log1p target-transformed spec marker */
#define C_API_ENSEMBLE_MASK_INCLUDE_CTR       (1u << 6)  /*!< Include CatCTR columns [n_raw, n_after_ctr) */
#define C_API_ENSEMBLE_MASK_INCLUDE_FP        (1u << 7)  /*!< Include FeaturePool columns [n_after_ctr, n_after_fp) */
#define C_API_ENSEMBLE_MASK_INCLUDE_NA        (1u << 8)  /*!< Include NA-summary columns [n_after_oblique, n_total_cols) */

/*!
 * \brief Compute DiverseEnsemble auto-gating decisions, thresholds, and compatibility flags in C++.
 *
 * Parses ``request_json`` (a JSON object; unknown fields and non-integral integer fields are
 * rejected) together with ``base_params_str`` (whitespace-separated ``key=value`` pairs parsed
 * with Falcata ``Config`` alias/duplicate precedence, or a JSON object / ``[[k, v], ...]`` pair
 * array canonicalized via ``Config::alias_table()``) and writes a JSON object describing all
 * resolved gating booleans, thresholds, densities, and compatibility checks into ``out_str``.
 *
 * Request JSON fields (all optional with defaults):
 * ``task`` ("binary"|"regression"|"multiclass"), ``preset``, ``default_device_type``, ``n_rows``,
 * ``n_raw_features``, ``num_class``, ``nfold``, ``min_class_count``, ``minority_rate`` (<0 unset),
 * ``imbalance_threshold``, ``na_rate``, ``n_orig_num``, ``n_cat``, ``n_promoted_bin``,
 * ``ctr_cat_cards`` (int array), ``n_fp_num`` (<0 defaults to ``n_orig_num``), ``n_fp_cont_num``,
 * boolean flags (``is_sparse``, ``has_inf``, ``has_custom_specs``, ``has_compression``,
 * ``small_n_scaling``, ``include_oblique``, ``reg_rec_huber``, ``reg_rec_log1p``), ``reg_y_min``,
 * tri-state flags ``-1=auto / 0=false / 1=true`` (``imbalance``, ``skewed_target``,
 * ``include_linear_trees``, ``include_sparse_oblique``, ``cat_ctr``, ``cat_ctr_rsfc``,
 * ``cat_ctr_nested``, ``feature_interactions``, ``groupby_aggs``, ``freq_encoding``,
 * ``row_stats``, ``sparse_svd``, ``missing_summary``, ``sparse_pruning``, ``rff_kernel``,
 * ``neural_tabular``), ``sparse_svd_rank``, ``cat_high_card_threshold``,
 * ``sparse_missing_threshold``, ``sparse_gain_threshold``, ``rff_n_features``,
 * ``oblique_densities`` (number array), ``oblique_n_num_cols`` (<0 defaults to ``n_orig_num``).
 *
 * Response JSON fields:
 * ``imbalance_applied``, ``effective_tail_bin_fraction`` (-1 when unchanged),
 * ``effective_device_type``, ``is_cuda_dev``, ``has_fixed_width_params``, ``base_linear_tree``,
 * ``base_has_missing_value_policy``, ``base_has_min_sum_hessian_in_leaf``,
 * ``base_has_max_cat_bins``, ``base_has_max_bin``, ``base_has_tail_bin_fraction``,
 * ``base_split_axis_is_sparse_oblique``, ``use_small_n``, ``reg_l2_ok``, ``lin_compat_ok``,
 * ``disallow_gbdt_pl``, ``disallow_sparse_oblique``, ``disallow_oblivious``,
 * ``strip_rf_breiman_leaves``, ``rff_obj_ok``, ``rff_error_code`` (0=ok, 1=bad_obj, 2=sparse,
 * 3=width>4096), ``neural_error_code`` (0=ok, 1=bad_obj, 2=sparse_or_no_features),
 * ``skew_error_code`` (0=ok, 1=non_l2_or_reg_sqrt), ``apply_skewed_regression``, ``want_huber``,
 * ``want_log1p``, ``apply_linear_trees``, ``sparse_oblique_error_code`` (0=ok, 1=has_cats,
 * 2=is_sparse, 3=has_inf, 4=disallow_base_params), ``apply_sparse_oblique``,
 * ``cat_ctr_error_code`` (0=ok, 1=num_class>64), ``should_apply_cat_ctr``, ``apply_cat_ctr``,
 * ``apply_cat_ctr_rsfc``, ``eff_max_rsfc``, ``eff_rsfc_min_gain``,
 * ``effective_cat_high_card_threshold``, ``fp_error_code`` (0=ok, 1=num_class>1024),
 * ``apply_feature_pool``, ``use_fi``, ``use_gb``, ``use_freq``, ``use_row_stats``,
 * ``use_sparse_svd``, ``eff_max_inter``, ``eff_max_gb``, ``eff_low_card_gb``, ``eff_max_freq``,
 * ``eff_min_freq_card``, ``eff_row_stats``, ``eff_svd_rank``, ``eff_min_inter_gain``,
 * ``apply_oblique``, ``oblique_uses_orig_num``, ``expect_nested_ctr_ob_policy``,
 * ``oblique_densities``, ``apply_na_summary``, ``na_summary_blocks``,
 * ``effective_sparse_gain_threshold``.
 *
 * Follows the standard two-pass buffer sizing pattern: ``*out_len`` always receives the required
 * byte length including the NUL terminator, and ``out_str`` is populated when
 * ``*out_len <= buffer_len`` and ``out_str != nullptr``.
 *
 * \param request_json    Non-null UTF-8 JSON object specifying dataset profile and user gating flags
 * \param base_params_str Optional ``base_params`` string (``key=value`` or JSON; may be nullptr)
 * \param buffer_len      Capacity of ``out_str`` in bytes (>= 0)
 * \param[out] out_len    Required byte length including trailing NUL terminator
 * \param[out] out_str    Optional output buffer receiving the resolved plan JSON
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsemblePlanAutoGating(
    const char* request_json,
    const char* base_params_str,
    int64_t buffer_len,
    int64_t* out_len,
    char* out_str);

/*!
 * \brief Classify candidate DiverseEnsemble specs against ``base_params`` and ``task`` in C++.
 *
 * Canonicalizes ``base_params_str`` and every ``spec_params_strs[i]`` up front (atomic on parse
 * failure: no output buffer is modified if any input fails to parse) using Falcata's
 * ``Config::alias_table()``, and populates:
 * - ``out_archetype_ids[i]``: structural archetype ID (0..11, or ``explicit_archetypes[i]`` when >= 0),
 * - ``out_boosting_kinds[i]``: one of ``C_API_ENSEMBLE_BOOSTING_*`` (0..4),
 * - ``out_spec_flags[i]``: bitwise OR of ``C_API_ENSEMBLE_SPEC_OUT_*``, and
 * - ``*out_compat_flags``: bitwise OR of ``C_API_ENSEMBLE_COMPAT_*``.
 *
 * \param task                Task name: ``"binary"``, ``"regression"``, or ``"multiclass"``
 * \param default_device_type Optional fallback device type (e.g. ``"cpu"`` or ``"cuda"``; nullptr -> ``"cpu"``)
 * \param base_params_str     Optional ``base_params`` string (``key=value`` or JSON; may be nullptr)
 * \param num_specs           Number of candidate specs (>= 0; 0 still populates ``out_compat_flags``)
 * \param spec_names          Optional array of ``num_specs`` spec name strings (may be nullptr)
 * \param spec_params_strs    Optional array of ``num_specs`` per-spec param strings (may be nullptr)
 * \param explicit_archetypes Optional array of ``num_specs`` explicit archetype IDs (< 0 resolves automatically)
 * \param spec_input_flags    Optional array of ``num_specs`` input bitmasks (``C_API_ENSEMBLE_SPEC_IN_*``)
 * \param[out] out_archetype_ids  Optional length-``num_specs`` array of resolved archetype IDs
 * \param[out] out_boosting_kinds Optional length-``num_specs`` array of ``C_API_ENSEMBLE_BOOSTING_*``
 * \param[out] out_spec_flags     Optional length-``num_specs`` array of ``C_API_ENSEMBLE_SPEC_OUT_*`` bitmasks
 * \param[out] out_compat_flags   Optional pointer receiving ``C_API_ENSEMBLE_COMPAT_*`` bitmask
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleClassifySpecs(
    const char* task,
    const char* default_device_type,
    const char* base_params_str,
    int num_specs,
    const char* const* spec_names,
    const char* const* spec_params_strs,
    const int32_t* explicit_archetypes,
    const uint32_t* spec_input_flags,
    int32_t* out_archetype_ids,
    int32_t* out_boosting_kinds,
    uint32_t* out_spec_flags,
    uint32_t* out_compat_flags);

/*!
 * \brief Build the unified ``[num_specs x n_total_cols]`` per-spec ``int8_t`` feature mask matrix in C++.
 *
 * Given the monotonic unified feature column boundaries
 * ``0 <= n_raw <= n_after_ctr <= n_after_fp_inter <= n_after_fp <= n_after_oblique <= n_total_cols``,
 * optional raw-column ``sparse_mask``, ``oblique_uses_orig_num``, optional FeaturePool GroupBy
 * layout (``fp_num_groupby``, ``fp_groupby_stride``), and per-spec ``C_API_ENSEMBLE_MASK_*``
 * bitmask ``spec_mask_flags``, populates row-major ``out_masks`` with 0/1 feature visibility flags
 * for every spec in a single call. When ``C_API_ENSEMBLE_MASK_IS_NO_INTERACTION`` is set, pairwise
 * interaction columns are zeroed only if at least one other column remains active.
 *
 * \param n_raw                 Number of raw input columns
 * \param n_after_ctr           End column index after CatCTR columns
 * \param n_after_fp_inter      End column index after FeaturePool pairwise interactions
 * \param n_after_fp            End column index after all FeaturePool columns
 * \param n_after_oblique       End column index after ObliquePool projections
 * \param n_total_cols          Total column count including trailing NA-summary columns
 * \param sparse_mask           Optional byte mask of length ``sparse_mask_len`` (0 hides column)
 * \param sparse_mask_len       Length of ``sparse_mask`` in ``[0, n_total_cols]`` (0 if unused)
 * \param oblique_uses_orig_num Non-zero if ObliquePool projects original numeric features (hides CTR from oblique specs)
 * \param fp_num_groupby        Number of FeaturePool GroupBy feature groups (>= 0)
 * \param fp_groupby_stride     Columns per FeaturePool GroupBy group (when 5, linear specs mask relative-ratio col +4)
 * \param num_specs             Number of specs (>= 0)
 * \param spec_mask_flags       Length-``num_specs`` array of ``C_API_ENSEMBLE_MASK_*`` bitmasks
 * \param[out] out_masks        Pre-allocated row-major ``num_specs * n_total_cols`` ``int8_t`` mask matrix
 * \param[out] out_any_masked   Optional pointer set to 1 if any entry in ``out_masks`` is 0, else 0
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EnsembleBuildSpecFeatureMasks(
    int n_raw,
    int n_after_ctr,
    int n_after_fp_inter,
    int n_after_fp,
    int n_after_oblique,
    int n_total_cols,
    const int8_t* sparse_mask,
    int sparse_mask_len,
    int oblique_uses_orig_num,
    int fp_num_groupby,
    int fp_groupby_stride,
    int num_specs,
    const uint32_t* spec_mask_flags,
    int8_t* out_masks,
    int* out_any_masked);

typedef void* CausalForestHandle;  /*!< \brief Handle of CausalForest / UpliftForest. */

/*!
 * \brief Fit a GPU/CPU GRF-style Causal Forest or YDF-style Uplift Forest.
 *
 * Uses quantile-binned treatment-stratified histograms (6-tuple sufficient statistics
 * ``(s1, sw, sy, sww, swy, st)``), deterministic Philox4x32-10 half-sample and honest splitting,
 * optional native C++ stratified K-fold Robinson/R-learner orthogonalization via Falcata GBDT,
 * and fused shared-memory GPU split search matching CPU execution.
 *
 * When ``ci_group_size >= 2``, ``num_trees`` is rounded up to a multiple of ``ci_group_size``
 * so every tree belongs to a complete half-sample BLB group, and ``subsample_fraction`` must
 * satisfy ``0 < subsample_fraction <= 0.5``.
 *
 * \param data_row_major        Row-major float32 feature matrix (nrow * ncol)
 * \param nrow                  Number of training rows (2 <= nrow <= INT32_MAX)
 * \param ncol                  Number of features (>= 1)
 * \param y                     Outcome vector of length nrow (finite float64)
 * \param treatment             Treatment vector of length nrow (binary {0, 1} for uplift;
 *                              arbitrary finite float64 with positive variance for GRF)
 * \param sample_weight         Optional non-negative sample weights of length nrow (may be nullptr)
 * \param treatment_arm         Optional binary {0, 1} original treatment arm indicator of length nrow
 *                              (may be nullptr; preserves min_treatment_leaf when passing pre-residualized W)
 * \param y_hat                 Optional precomputed nuisance outcome E[Y|X] of length nrow (may be nullptr)
 * \param w_hat                 Optional precomputed nuisance propensity E[W|X] of length nrow (may be nullptr)
 * \param num_trees             Requested number of trees (>= 1; rounded up to a multiple of ci_group_size when >= 2)
 * \param max_depth             Maximum depth per tree (1..20)
 * \param max_leaves            Maximum leaves per tree (>= 2; capped at 2^max_depth)
 * \param max_bins              Maximum histogram bins per feature (2..255; bin 255 reserved for NaN)
 * \param min_samples_leaf      Minimum weighted observations per child leaf (>= 1)
 * \param min_treatment_leaf    Minimum treated & control weight per child leaf for binary treatment (>= 1)
 * \param criterion             0 = grf, 1 = kl, 2 = euclidean, 3 = chi_squared
 * \param honest                1 = strict honest disjoint structure/estimation split, 0 = in-sample leaf estimates
 * \param honest_fraction       Fraction of each tree's subsample reserved for honest leaf estimation in (0, 1)
 * \param subsample_fraction    Subsample fraction per tree in (0, 1] (must be <= 0.5 when ci_group_size >= 2)
 * \param colsample_fraction    Fraction of candidate features sampled per node in (0, 1]
 * \param alpha_imbalance       Minimum child weight (and stabilized variance) fraction of parent in [0, 0.5)
 * \param stabilize_splits      1 = GRF treatment-variance balance constraint, 0 = weight balance only
 * \param normalization_penalty 1 = Rzepakowski-Jaroszewicz uplift split normalization, 0 = raw divergence gain
 * \param ci_group_size         Trees per Bootstrap-of-Little-Bags half-sample group (>= 1; >= 2 enables BLB variance)
 * \param default_aggregation   Default inference aggregation saved in model: 0 = grf, 1 = tree_mean
 * \param orthogonalize         1 = apply Robinson/R-learner centering (criterion == 0 only), 0 = raw W and Y
 * \param nuisance_folds        Number of stratified cross-fitting folds (>= 2) when orthogonalize == 1
 * \param nuisance_params       Optional space-separated Falcata parameter overrides for nuisance GBDT (may be nullptr)
 * \param use_cuda              Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param gpu_device_id         CUDA device ordinal (>= 0); preserved in the model for subsequent CUDA prediction
 * \param seed                  Deterministic 64-bit Philox4x32-10 seed
 * \param num_threads           OpenMP threads on CPU (<= 0 uses default)
 * \param[out] out_y_hat        Optional output buffer of length nrow receiving used/fitted E[Y|X] (may be nullptr)
 * \param[out] out_w_hat        Optional output buffer of length nrow receiving used/fitted E[W|X] (may be nullptr)
 * \param[out] out_handle       Output CausalForestHandle; free with FLC_CausalForestFree
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CausalForestFit(const float* data_row_major,
                                         int64_t nrow,
                                         int32_t ncol,
                                         const double* y,
                                         const double* treatment,
                                         const double* sample_weight,
                                         const uint8_t* treatment_arm,
                                         const double* y_hat,
                                         const double* w_hat,
                                         int32_t num_trees,
                                         int32_t max_depth,
                                         int32_t max_leaves,
                                         int32_t max_bins,
                                         int32_t min_samples_leaf,
                                         int32_t min_treatment_leaf,
                                         int32_t criterion,
                                         int32_t honest,
                                         double honest_fraction,
                                         double subsample_fraction,
                                         double colsample_fraction,
                                         double alpha_imbalance,
                                         int32_t stabilize_splits,
                                         int32_t normalization_penalty,
                                         int32_t ci_group_size,
                                         int32_t default_aggregation,
                                         int32_t orthogonalize,
                                         int32_t nuisance_folds,
                                         const char* nuisance_params,
                                         int32_t use_cuda,
                                         int32_t gpu_device_id,
                                         uint64_t seed,
                                         int32_t num_threads,
                                         double* out_y_hat,
                                         double* out_w_hat,
                                         CausalForestHandle* out_handle);

/*!
 * \brief Predict CATE / uplift (and optional exact GRF influence-function BLB standard error) on CPU or CUDA.
 *
 * \param handle           Fitted CausalForestHandle
 * \param data_row_major   Row-major float32 feature matrix (nrow * ncol); may be nullptr when nrow == 0
 * \param nrow             Number of rows to predict (>= 0)
 * \param ncol             Number of features (must match fitted model)
 * \param aggregation_mode -1 = model default, 0 = exact O(T*D) GRF forest-weighted CATE, 1 = tree-averaged leaf CATE
 * \param use_cuda         Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param num_threads      OpenMP threads on CPU (<= 0 uses default)
 * \param[out] out_cate    Output CATE/uplift vector of length nrow (NaN if no valid tree contributes)
 * \param[out] out_std     Optional (may be nullptr) output Bayes-debiased BLB standard error vector of length nrow
 *                         (NaN when ci_group_size < 2 or fewer than 2 complete valid half-sample groups exist)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CausalForestPredict(CausalForestHandle handle,
                                             const float* data_row_major,
                                             int64_t nrow,
                                             int32_t ncol,
                                             int32_t aggregation_mode,
                                             int32_t use_cuda,
                                             int32_t num_threads,
                                             double* out_cate,
                                             double* out_std);

/*!
 * \brief Predict CATE / uplift and two-sided ``(1 - alpha)`` asymptotic confidence intervals natively.
 *
 * \param handle           Fitted CausalForestHandle
 * \param data_row_major   Row-major float32 feature matrix (nrow * ncol); may be nullptr when nrow == 0
 * \param nrow             Number of rows to predict (>= 0)
 * \param ncol             Number of features (must match fitted model)
 * \param aggregation_mode -1 = model default, 0 = grf, 1 = tree_mean
 * \param alpha            Two-sided significance level in (0, 1) (e.g., 0.05 for 95% CI)
 * \param use_cuda         Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param num_threads      OpenMP threads on CPU (<= 0 uses default)
 * \param[out] out_cate    Output CATE vector of length nrow
 * \param[out] out_lower   Output lower CI bound vector of length nrow
 * \param[out] out_upper   Output upper CI bound vector of length nrow
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CausalForestPredictInterval(CausalForestHandle handle,
                                                     const float* data_row_major,
                                                     int64_t nrow,
                                                     int32_t ncol,
                                                     int32_t aggregation_mode,
                                                     double alpha,
                                                     int32_t use_cuda,
                                                     int32_t num_threads,
                                                     double* out_cate,
                                                     double* out_lower,
                                                     double* out_upper);

/*!
 * \brief Estimate Sample Average Treatment Effect (SATE = mean_{x in X} tau(x)) and its exact
 *        joint half-sample BLB standard error and ``(1 - alpha)`` confidence interval.
 *
 * Accounts for cross-row correlation induced by shared trees and half-samples by aggregating
 * per-tree influence functions across all rows before computing Bayes-debiased BLB variance.
 *
 * \param handle           Fitted CausalForestHandle
 * \param data_row_major   Row-major float32 feature matrix (nrow * ncol); may be nullptr when nrow == 0
 * \param nrow             Number of evaluation rows (>= 0)
 * \param ncol             Number of features (must match fitted model)
 * \param aggregation_mode -1 = model default, 0 = grf, 1 = tree_mean
 * \param alpha            Two-sided significance level in (0, 1)
 * \param use_cuda         Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param num_threads      OpenMP threads on CPU (<= 0 uses default)
 * \param[out] out_ate     Output SATE estimate (NaN if nrow == 0 or no valid predictions)
 * \param[out] out_se      Optional output joint BLB standard error (may be nullptr)
 * \param[out] out_lower   Optional output lower CI bound (may be nullptr)
 * \param[out] out_upper   Optional output upper CI bound (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CausalForestEstimateATE(CausalForestHandle handle,
                                                 const float* data_row_major,
                                                 int64_t nrow,
                                                 int32_t ncol,
                                                 int32_t aggregation_mode,
                                                 double alpha,
                                                 int32_t use_cuda,
                                                 int32_t num_threads,
                                                 double* out_ate,
                                                 double* out_se,
                                                 double* out_lower,
                                                 double* out_upper);

/*!
 * \brief Compute tie-invariant uplift evaluation metrics (Qini, AUUC, Uplift-at-k) natively in C++.
 *
 * Cumulative curves are evaluated at distinct predicted score thresholds (tie blocks are aggregated
 * as a unit) and boundary ties in Uplift-at-k use exact expected-value interpolation, guaranteeing
 * strict permutation invariance and zero excess score for constant predictions.
 *
 * \param y_true            Finite outcome vector of length nrow
 * \param uplift_pred       Finite predicted uplift vector of length nrow
 * \param treatment         Binary {0, 1} treatment vector of length nrow (both arms required)
 * \param nrow              Number of rows (>= 1)
 * \param k_fraction        Top fraction in (0, 1] for Uplift-at-k
 * \param normalize         1 = normalize Qini by total treated count and return excess AUUC above random;
 *                          0 = return raw excess Qini area and raw AUUC area
 * \param[out] out_qini     Optional output Qini score (may be nullptr)
 * \param[out] out_auuc     Optional output AUUC score (may be nullptr)
 * \param[out] out_uplift_k Optional output Uplift-at-k score (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_UpliftMetrics(const double* y_true,
                                       const double* uplift_pred,
                                       const double* treatment,
                                       int64_t nrow,
                                       double k_fraction,
                                       int32_t normalize,
                                       double* out_qini,
                                       double* out_auuc,
                                       double* out_uplift_k);

/*!
 * \brief Query complete fitted metadata and gain-weighted feature importances from a CausalForestHandle.
 *
 * All output pointers are optional (may be nullptr). When ``out_feature_importances`` is non-null,
 * it must point to a caller-allocated buffer of at least ``num_features`` float64 elements.
 *
 * \param handle                      Fitted CausalForestHandle
 * \param[out] out_num_trees          Actual number of fitted trees
 * \param[out] out_num_features       Number of input features
 * \param[out] out_max_depth          Configured max_depth
 * \param[out] out_max_leaves         Configured max_leaves
 * \param[out] out_max_bins           Configured max_bins
 * \param[out] out_min_samples_leaf   Configured min_samples_leaf
 * \param[out] out_min_treatment_leaf Configured min_treatment_leaf
 * \param[out] out_criterion          Split criterion id (0..3)
 * \param[out] out_honest             1 if honest, 0 otherwise
 * \param[out] out_stabilize_splits   1 if stabilized, 0 otherwise
 * \param[out] out_norm_penalty       1 if uplift normalization enabled, 0 otherwise
 * \param[out] out_ci_group_size      BLB group size
 * \param[out] out_default_agg        Default aggregation id (0 = grf, 1 = tree_mean)
 * \param[out] out_seed               64-bit Philox seed
 * \param[out] out_honest_fraction    Configured honest_fraction
 * \param[out] out_subsample_fraction Configured subsample_fraction
 * \param[out] out_colsample_fraction Configured colsample_fraction
 * \param[out] out_alpha_imbalance    Configured alpha_imbalance
 * \param[out] out_feature_importances Optional buffer of length num_features for raw gain importances
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CausalForestGetInfo(CausalForestHandle handle,
                                             int32_t* out_num_trees,
                                             int32_t* out_num_features,
                                             int32_t* out_max_depth,
                                             int32_t* out_max_leaves,
                                             int32_t* out_max_bins,
                                             int32_t* out_min_samples_leaf,
                                             int32_t* out_min_treatment_leaf,
                                             int32_t* out_criterion,
                                             int32_t* out_honest,
                                             int32_t* out_stabilize_splits,
                                             int32_t* out_norm_penalty,
                                             int32_t* out_ci_group_size,
                                             int32_t* out_default_agg,
                                             uint64_t* out_seed,
                                             double* out_honest_fraction,
                                             double* out_subsample_fraction,
                                             double* out_colsample_fraction,
                                             double* out_alpha_imbalance,
                                             double* out_feature_importances);

/*!
 * \brief Save a fitted CausalForestHandle to a native FLCF binary file.
 *
 * \param handle   Fitted CausalForestHandle
 * \param filename Destination file path (UTF-8, non-null)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CausalForestSaveToFile(CausalForestHandle handle, const char* filename);

/*!
 * \brief Serialize a fitted CausalForestHandle to a caller-provided buffer (two-call contract).
 *
 * Call once with ``buffer_len == 0`` (and ``out_buffer == nullptr``) to obtain the required byte
 * size in ``*out_len``, then call again with a buffer of at least ``*out_len`` bytes.
 *
 * \param handle          Fitted CausalForestHandle
 * \param buffer_len      Size of out_buffer in bytes (0 to query required size)
 * \param[out] out_len    Required/written byte length
 * \param[out] out_buffer Destination buffer (may be nullptr when buffer_len == 0)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CausalForestSaveToBuffer(CausalForestHandle handle,
                                                  int64_t buffer_len,
                                                  int64_t* out_len,
                                                  char* out_buffer);

/*!
 * \brief Load a CausalForestHandle from a native FLCF binary file.
 *
 * \param filename        Path to FLCF binary file (non-null)
 * \param gpu_device_id   CUDA device ordinal for subsequent GPU prediction (>= 0; < 0 keeps stored ordinal)
 * \param[out] out_handle Output CausalForestHandle; free with FLC_CausalForestFree
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CausalForestLoadFromFile(const char* filename,
                                                  int32_t gpu_device_id,
                                                  CausalForestHandle* out_handle);

/*!
 * \brief Deserialize a CausalForestHandle from an FLCF binary buffer.
 *
 * \param buffer          Pointer to FLCF binary bytes
 * \param buffer_len      Byte length of buffer (>= 0)
 * \param gpu_device_id   CUDA device ordinal for subsequent GPU prediction (>= 0; < 0 keeps stored ordinal)
 * \param[out] out_handle Output CausalForestHandle; free with FLC_CausalForestFree
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CausalForestLoadFromBuffer(const char* buffer,
                                                    int64_t buffer_len,
                                                    int32_t gpu_device_id,
                                                    CausalForestHandle* out_handle);

/*!
 * \brief Free a CausalForestHandle allocated by FLC_CausalForestFit or FLC_CausalForestLoad*.
 *
 * \param handle Handle to release (nullptr is a safe no-op)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CausalForestFree(CausalForestHandle handle);

/* ============================================================================
 * Native Conformal Prediction C API (Split, Normalized, CQR, CV+/Jackknife+,
 * NexCP weighted conformal, and Multiclass LAC / APS / RAPS)
 * ============================================================================ */

/*!
 * \brief Compute exponential recency weights ``w_i = decay^(n - 1 - i)`` for NexCP.
 *
 * \param n               Number of calibration rows (>= 1)
 * \param decay           Exponential decay factor in (0, 1]
 * \param[out] out_weights Pre-allocated array of length ``n``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ConformalExpDecayWeights(int64_t n, double decay, double* out_weights);

/*!
 * \brief Compute exact finite-sample conformal quantile(s) of nonconformity scores.
 *
 * When ``weights`` is nullptr, computes the ``ceil((1 - alpha) * (n + test_weight))``-th
 * smallest score (with ``test_weight == 1.0`` giving the standard ``ceil((1 - alpha) * (n + 1))``
 * conformal quantile, returning ``+inf`` when that rank exceeds ``n``).
 * When ``weights`` is non-null, computes the exact non-exchangeable weighted conformal quantile
 * (Barber et al., 2023) with test-point weight ``test_weight`` placed at ``+inf``.
 *
 * \param scores        Array of ``n`` finite calibration nonconformity scores
 * \param n             Number of calibration scores (>= 1)
 * \param weights       Optional array of ``n`` non-negative calibration weights (may be nullptr)
 * \param test_weight   Positive test-point weight (default 1.0; finite and > 0)
 * \param alphas        Array of ``num_alphas`` miscoverage levels strictly in (0, 1)
 * \param num_alphas    Number of alpha levels (>= 1)
 * \param[out] out_quantiles Pre-allocated array of length ``num_alphas`` for output quantiles
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ConformalQuantile(const double* scores,
                                           int64_t n,
                                           const double* weights,
                                           double test_weight,
                                           const double* alphas,
                                           int32_t num_alphas,
                                           double* out_quantiles);

/*!
 * \brief Compute conformal regression nonconformity scores and optional conformal quantile(s).
 *
 * Modes:
 *   - 0 (Split): ``|y - pred_a|`` (``pred_b`` ignored / may be nullptr)
 *   - 1 (Normalized Split): ``|y - pred_a| / max(pred_b, eps)`` where ``pred_b`` is scale sigma >= 0
 *   - 2 (CQR additive): ``max(pred_a - y, y - pred_b)`` where ``pred_a=q_lo, pred_b=q_hi``
 *   - 3 (CQR-r multiplicative): ``max(pred_a - y, y - pred_b) / max(pred_b - pred_a, eps)``
 *
 * \param mode          Regression conformal mode (0..3)
 * \param y_cal         Calibration targets (length ``n``)
 * \param pred_a        Point predictions (modes 0, 1) or lower quantile predictions (modes 2, 3)
 * \param pred_b        Scale estimates sigma >= 0 (mode 1) or upper quantile predictions (modes 2, 3);
 *                      may be nullptr for mode 0
 * \param n             Number of calibration rows (>= 1)
 * \param eps           Positive floor for scale/width normalization (> 0)
 * \param weights       Optional non-negative calibration weights (length ``n``, may be nullptr)
 * \param test_weight   Positive test-point weight (> 0)
 * \param alphas        Optional array of ``num_alphas`` miscoverage levels in (0, 1)
 * \param num_alphas    Number of alpha levels (0 to skip quantile computation)
 * \param[out] out_scores    Optional array of length ``n`` to receive per-row scores (may be nullptr)
 * \param[out] out_quantiles Optional array of length ``num_alphas`` for quantiles (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ConformalRegressionCalibrate(int32_t mode,
                                                      const double* y_cal,
                                                      const double* pred_a,
                                                      const double* pred_b,
                                                      int64_t n,
                                                      double eps,
                                                      const double* weights,
                                                      double test_weight,
                                                      const double* alphas,
                                                      int32_t num_alphas,
                                                      double* out_scores,
                                                      double* out_quantiles);

/*!
 * \brief Predict conformal regression intervals ``[out_lower, out_upper]`` for ``n_test`` rows.
 *
 * \param mode        Regression conformal mode (0..3)
 * \param pred_a      Test point predictions (modes 0, 1) or lower quantile predictions (modes 2, 3)
 * \param pred_b      Test scale sigma >= 0 (mode 1) or upper quantile predictions (modes 2, 3);
 *                    may be nullptr for mode 0
 * \param n_test      Number of test rows (>= 0)
 * \param q_hat       Calibrated conformal quantile (may be +inf)
 * \param eps         Positive floor for scale/width normalization (> 0)
 * \param num_threads OpenMP thread count (<= 0 uses default)
 * \param[out] out_lower Pre-allocated lower bound array of length ``n_test``
 * \param[out] out_upper Pre-allocated upper bound array of length ``n_test``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ConformalRegressionPredict(int32_t mode,
                                                    const double* pred_a,
                                                    const double* pred_b,
                                                    int64_t n_test,
                                                    double q_hat,
                                                    double eps,
                                                    int32_t num_threads,
                                                    double* out_lower,
                                                    double* out_upper);

/*!
 * \brief Prepare per-fold sorted OOF residuals and rescaled weight arrays for CV+ / Jackknife+ / CQR-CV+.
 *
 * Caller allocates:
 *   - ``out_fold_offsets``: length ``num_folds + 1``
 *   - ``out_sorted_scores``: length ``n`` (uses ``out_fold_offsets[num_folds]`` entries)
 *   - ``out_sorted_weights``: length ``n`` (rescaled by ``1 / out_weight_scale``)
 *   - ``out_prefix_weights``: length ``n + num_folds`` (one leading 0.0 sentinel per fold)
 *
 * \param mode                     Regression conformal mode (0..3)
 * \param y_cal                    Calibration targets (length ``n``)
 * \param oof_a                    Out-of-fold point predictions (modes 0, 1) or lower quantiles (modes 2, 3)
 * \param oof_b                    Out-of-fold sigma >= 0 (mode 1) or upper quantiles (modes 2, 3); nullptr for mode 0
 * \param fold_ids                 Fold assignment for each row in ``[0, num_folds)`` (length ``n``)
 * \param n                        Number of calibration rows (>= 1)
 * \param num_folds                Number of CV folds (>= 1)
 * \param eps                      Positive floor for normalization (> 0)
 * \param weights                  Optional non-negative calibration weights (length ``n``, may be nullptr)
 * \param[out] out_fold_offsets    Per-fold start offsets (length ``num_folds + 1``)
 * \param[out] out_sorted_scores   Sorted per-fold nonconformity scores (length ``n``)
 * \param[out] out_sorted_weights  Rescaled per-fold positive weights (length ``n``)
 * \param[out] out_prefix_weights  Cumulative rescaled weight prefix sums per fold (length ``n + num_folds``)
 * \param[out] out_total_cal_weight Total rescaled positive calibration weight sum
 * \param[out] out_weight_scale    Maximum calibration weight used for rescaling (1.0 when unweighted)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ConformalCVPlusPrepare(int32_t mode,
                                                const double* y_cal,
                                                const double* oof_a,
                                                const double* oof_b,
                                                const int32_t* fold_ids,
                                                int64_t n,
                                                int32_t num_folds,
                                                double eps,
                                                const double* weights,
                                                int64_t* out_fold_offsets,
                                                double* out_sorted_scores,
                                                double* out_sorted_weights,
                                                double* out_prefix_weights,
                                                double* out_total_cal_weight,
                                                double* out_weight_scale);

/*!
 * \brief Predict Barber et al. (2021) CV+ / Jackknife+ / CQR-CV+ intervals for ``n_test`` rows.
 *
 * Uses O(K log^2 n) weighted-median-of-midpoints selection across the K pre-sorted fold
 * arrays (or O(n) expected-time weighted quickselect when ``num_folds > 256``), parallelized
 * across test rows with OpenMP. Prepared arrays must be passed unmodified from
 * ``FLC_ConformalCVPlusPrepare``.
 *
 * \param mode             Regression conformal mode (0..3)
 * \param fold_offsets     Prepared fold offsets (length ``num_folds + 1``)
 * \param sorted_scores    Prepared per-fold sorted scores (length ``num_scores``)
 * \param sorted_weights   Prepared per-fold rescaled positive weights (length ``num_scores``)
 * \param prefix_weights   Prepared per-fold cumulative weight prefix sums (length ``num_scores + num_folds``)
 * \param num_scores       Number of active positive-weight scores (``fold_offsets[num_folds]``)
 * \param total_cal_weight Total rescaled calibration weight from ``FLC_ConformalCVPlusPrepare``
 * \param weight_scale     Weight scale factor from ``FLC_ConformalCVPlusPrepare``
 * \param num_folds        Number of CV folds (>= 1)
 * \param test_weight      Positive test-point weight (> 0; 1.0 for standard CV+)
 * \param alpha            Target miscoverage rate strictly in (0, 1)
 * \param eps              Positive floor for normalization (> 0)
 * \param fold_pred_a      Row-major ``[n_test, num_folds]`` fold point (modes 0, 1) or lower quantile (modes 2, 3) predictions
 * \param fold_pred_b      Row-major ``[n_test, num_folds]`` fold sigma (mode 1) or upper quantile (modes 2, 3) predictions; nullptr for mode 0
 * \param n_test           Number of test rows (>= 0)
 * \param num_threads      OpenMP thread count (<= 0 uses default, capped by FLC_SetMaxThreads)
 * \param[out] out_lower   Pre-allocated lower bound array of length ``n_test``
 * \param[out] out_upper   Pre-allocated upper bound array of length ``n_test``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ConformalCVPlusPredict(int32_t mode,
                                                const int64_t* fold_offsets,
                                                const double* sorted_scores,
                                                const double* sorted_weights,
                                                const double* prefix_weights,
                                                int64_t num_scores,
                                                double total_cal_weight,
                                                double weight_scale,
                                                int32_t num_folds,
                                                double test_weight,
                                                double alpha,
                                                double eps,
                                                const double* fold_pred_a,
                                                const double* fold_pred_b,
                                                int64_t n_test,
                                                int32_t num_threads,
                                                double* out_lower,
                                                double* out_upper);

/*!
 * \brief Calibrate conformal classification (LAC, APS, or RAPS) and compute conformal quantile(s).
 *
 * Modes: 0 = LAC, 1 = APS (Romano et al., 2020), 2 = RAPS (Angelopoulos et al., 2021).
 *
 * \param mode            Classification conformal mode (0..2)
 * \param probs_cal       Row-major ``[n, num_classes]`` predicted class probabilities (>= 0)
 * \param y_cal           Integer calibration labels in ``[0, num_classes)`` (length ``n``)
 * \param n               Number of calibration rows (>= 1)
 * \param num_classes     Number of classes (>= 2)
 * \param lambda_reg      RAPS size regularization weight (>= 0, used when mode == 2)
 * \param k_reg           RAPS regularization rank threshold (>= 0, used when mode == 2)
 * \param randomized      Non-zero enables randomized APS/RAPS scores for exact coverage
 * \param seed            Deterministic 64-bit PRNG seed for randomized scores
 * \param weights         Optional non-negative calibration weights (length ``n``, may be nullptr)
 * \param test_weight     Positive test-point weight (> 0)
 * \param alphas          Optional array of ``num_alphas`` miscoverage levels in (0, 1)
 * \param num_alphas      Number of alpha levels (0 to skip quantile computation)
 * \param num_threads     OpenMP thread count (<= 0 uses default)
 * \param[out] out_scores    Optional array of length ``n`` for per-row scores (may be nullptr)
 * \param[out] out_quantiles Optional array of length ``num_alphas`` for quantiles (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ConformalClassifyCalibrate(int32_t mode,
                                                    const double* probs_cal,
                                                    const int32_t* y_cal,
                                                    int64_t n,
                                                    int32_t num_classes,
                                                    double lambda_reg,
                                                    int32_t k_reg,
                                                    int32_t randomized,
                                                    uint64_t seed,
                                                    const double* weights,
                                                    double test_weight,
                                                    const double* alphas,
                                                    int32_t num_alphas,
                                                    int32_t num_threads,
                                                    double* out_scores,
                                                    double* out_quantiles);

/*!
 * \brief Predict conformal classification sets as a row-major ``[n_test, num_classes]`` uint8 mask.
 *
 * \param mode             Classification conformal mode (0..2)
 * \param probs_test       Row-major ``[n_test, num_classes]`` predicted class probabilities (>= 0)
 * \param n_test           Number of test rows (>= 0)
 * \param num_classes      Number of classes (>= 2)
 * \param q_hat            Calibrated conformal quantile (may be +inf)
 * \param lambda_reg       RAPS size regularization weight (>= 0, used when mode == 2)
 * \param k_reg            RAPS regularization rank threshold (>= 0, used when mode == 2)
 * \param randomized       Non-zero enables randomized APS/RAPS boundary tie-breaking
 * \param allow_empty_sets Non-zero permits empty prediction sets; 0 always includes argmax class
 * \param seed             Deterministic 64-bit PRNG seed for randomized sets
 * \param row_offset       Starting row index offset into the PRNG stream (useful for online/batched inference)
 * \param num_threads      OpenMP thread count (<= 0 uses default, capped by FLC_SetMaxThreads)
 * \param[out] out_sets    Pre-allocated row-major ``[n_test, num_classes]`` uint8 mask (1 = included)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ConformalClassifyPredict(int32_t mode,
                                                  const double* probs_test,
                                                  int64_t n_test,
                                                  int32_t num_classes,
                                                  double q_hat,
                                                  double lambda_reg,
                                                  int32_t k_reg,
                                                  int32_t randomized,
                                                  int32_t allow_empty_sets,
                                                  uint64_t seed,
                                                  uint64_t row_offset,
                                                  int32_t num_threads,
                                                  uint8_t* out_sets);

/*!
 * \brief Compute conformal regression interval diagnostics: coverage, mean/median width, Winkler score.
 *
 * \param y_true             True regression targets (length ``n``)
 * \param lower              Lower interval bounds (length ``n``)
 * \param upper              Upper interval bounds (length ``n``)
 * \param n                  Number of samples (>= 1)
 * \param alpha              Nominal miscoverage rate in (0, 1) for Winkler penalty (2 / alpha)
 * \param[out] out_coverage     Optional empirical coverage fraction (may be nullptr)
 * \param[out] out_mean_width   Optional mean interval width (may be nullptr)
 * \param[out] out_median_width Optional median interval width (may be nullptr)
 * \param[out] out_winkler      Optional mean Winkler interval score (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ConformalRegressionMetrics(const double* y_true,
                                                    const double* lower,
                                                    const double* upper,
                                                    int64_t n,
                                                    double alpha,
                                                    double* out_coverage,
                                                    double* out_mean_width,
                                                    double* out_median_width,
                                                    double* out_winkler);

/*!
 * \brief Compute conformal classification set diagnostics: coverage, mean size, singleton and empty rates.
 *
 * \param y_true                True integer class labels in ``[0, num_classes)`` (length ``n``)
 * \param pred_sets             Row-major ``[n, num_classes]`` uint8 prediction set mask
 * \param n                     Number of samples (>= 1)
 * \param num_classes           Number of classes (>= 2)
 * \param[out] out_coverage       Optional empirical coverage fraction (may be nullptr)
 * \param[out] out_mean_set_size  Optional average set cardinality (may be nullptr)
 * \param[out] out_singleton_rate Optional fraction of sets with cardinality == 1 (may be nullptr)
 * \param[out] out_empty_rate     Optional fraction of sets with cardinality == 0 (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_ConformalClassificationMetrics(const int32_t* y_true,
                                                        const uint8_t* pred_sets,
                                                        int64_t n,
                                                        int32_t num_classes,
                                                        double* out_coverage,
                                                        double* out_mean_set_size,
                                                        double* out_singleton_rate,
                                                        double* out_empty_rate);

/*!
 * \brief Pool the heads of a signed hurdle model over seeds and make the sign probabilities coherent.
 *
 * Two binary models for ``P(y > 0)`` and ``P(y < 0)`` that are trained independently can sum to more than one, which
 * implies a negative ``P(y = 0)``. For each row this function averages the probabilities and the probability-weighted
 * magnitudes over the seeds, derives the conditional magnitudes ``a`` (given positive) and ``b`` (given negative) from
 * those averages, and applies ``policy`` once to the pooled row. With excess ``e = p_pos + p_neg - 1 > 0``:
 *   - ``C_API_HURDLE_REPORT_ONLY``: nothing is changed; the implied zero mass ``-e`` is returned as it is;
 *   - ``C_API_HURDLE_MEAN_PRESERVING``: ``p_pos`` loses ``e*b/(a+b)`` and ``p_neg`` loses ``e*a/(a+b)`` (half each when
 *     ``a = b = 0``), which keeps ``p_pos*a - p_neg*b``. Only the signed mean is preserved: the event probabilities and
 *     the unsigned moments change;
 *   - ``C_API_HURDLE_PROPORTIONAL``: both are divided by ``p_pos + p_neg``, which changes the signed mean.
 *
 * Rows without excess are the same under every policy. Excess of at most ``(num_seeds + 2) * DBL_EPSILON`` is rounding
 * of the pooling and counts as none. Heads stored as ``float`` can exceed one by about 1e-7 through their own rounding;
 * ``out_max_excess`` tells such rows from real excess.
 *
 * Inputs are validated first, as a separate step: a probability that is not finite or outside ``[0, 1]``, or a
 * magnitude that is not finite, negative or above ``DBL_MAX / (2 * num_seeds)``, is an error that reports the number of
 * values of each kind, and no output is written. CPU and CUDA run the same IEEE double operations. A product of
 * a probability and a magnitude below about 1e-300 can underflow, which makes the pooled conditional mean imprecise.
 *
 * \param p_pos Probabilities of a positive target; element (row, seed) of each input is at
 *        ``row * row_stride + seed * seed_stride``
 * \param p_neg Probabilities of a negative target
 * \param mag_pos Conditional means of ``y`` given ``y > 0`` (>= 0)
 * \param mag_neg Conditional means of ``-y`` given ``y < 0`` (>= 0)
 * \param data_type Type of the four inputs, ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows
 * \param num_seeds Number of seeds to pool (>= 1), the same for every head
 * \param row_stride Distance in elements between consecutive rows
 * \param seed_stride Distance in elements between consecutive seeds
 * \param policy One of the ``C_API_HURDLE_*`` policies
 * \param is_device 1 when all inputs and row outputs are CUDA device (or managed) pointers, 0 for host memory. Device
 *        data stays on the device; only the counts and the maximum are copied to the host
 * \param device_id CUDA device of the pointers, or -1 to infer it; ignored for host memory
 * \param cuda_stream ``cudaStream_t`` to run on (nullptr for the default stream), synchronized before returning
 *        (not used when ``nrow`` is 0); ignored for host memory
 * \param num_threads Number of CPU threads (<= 0 for the default); ignored for device memory
 * \param[out] out_masses Row-major ``[nrow, 3]`` probabilities of a negative, zero and positive target (may be nullptr)
 * \param[out] out_cond_means Row-major ``[nrow, 2]`` pooled magnitudes given a negative and given a positive target, 0
 *        where that sign has no mass; the policy does not change them (may be nullptr)
 * \param[out] out_signed_mean ``nrow`` signed means: that of the pooled heads, bit for bit, except on rows changed by
 *        the proportional policy, where it is recomputed from the returned masses (may be nullptr)
 * \param[out] out_excess_count Host pointer: number of pooled rows with excess mass, before correction (may be nullptr)
 * \param[out] out_max_excess Host pointer: largest excess mass, before correction (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_HurdleReconcile(const void* p_pos,
                                         const void* p_neg,
                                         const void* mag_pos,
                                         const void* mag_neg,
                                         int data_type,
                                         int64_t nrow,
                                         int32_t num_seeds,
                                         int64_t row_stride,
                                         int64_t seed_stride,
                                         int policy,
                                         int is_device,
                                         int device_id,
                                         void* cuda_stream,
                                         int num_threads,
                                         double* out_masses,
                                         double* out_cond_means,
                                         double* out_signed_mean,
                                         int64_t* out_excess_count,
                                         double* out_max_excess);

/*!
 * \brief Extended variant of ``FLC_HurdleReconcile`` with explicit backend selection.
 * \param p_pos Positive-probability input buffer (host pointer when ``device_mode`` is 0 or 2; CUDA device pointer when 1)
 * \param p_neg Negative-probability input buffer (host pointer when ``device_mode`` is 0 or 2; CUDA device pointer when 1)
 * \param mag_pos Positive-magnitude input buffer (host pointer when ``device_mode`` is 0 or 2; CUDA device pointer when 1)
 * \param mag_neg Negative-magnitude input buffer (host pointer when ``device_mode`` is 0 or 2; CUDA device pointer when 1)
 * \param data_type ``C_API_DTYPE_FLOAT32`` or ``C_API_DTYPE_FLOAT64``
 * \param nrow Number of rows (>= 0)
 * \param num_seeds Number of seeds (>= 1)
 * \param row_stride Distance in elements between consecutive rows
 * \param seed_stride Distance in elements between consecutive seeds
 * \param policy One of the ``C_API_HURDLE_*`` policies
 * \param device_mode 0 = CPU, 1 = CUDA device pointers, 2 = Apple Metal GPU (host/UMA pointers)
 * \param device_id CUDA device ordinal or -1 to infer (used when ``device_mode == 1``)
 * \param cuda_stream Optional ``cudaStream_t`` (used when ``device_mode == 1``)
 * \param num_threads Number of CPU threads (<= 0 for default; used when ``device_mode == 0``)
 * \param[out] out_masses Optional row-major ``[nrow, 3]`` output masses
 * \param[out] out_cond_means Optional row-major ``[nrow, 2]`` output conditional means
 * \param[out] out_signed_mean Optional ``nrow`` output signed means
 * \param[out] out_excess_count Optional host pointer receiving count of rows with positive excess
 * \param[out] out_max_excess Optional host pointer receiving maximum excess
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_HurdleReconcileEx(const void* p_pos,
                                           const void* p_neg,
                                           const void* mag_pos,
                                           const void* mag_neg,
                                           int data_type,
                                           int64_t nrow,
                                           int32_t num_seeds,
                                           int64_t row_stride,
                                           int64_t seed_stride,
                                           int policy,
                                           int device_mode,
                                           int device_id,
                                           void* cuda_stream,
                                           int num_threads,
                                           double* out_masses,
                                           double* out_cond_means,
                                           double* out_signed_mean,
                                           int64_t* out_excess_count,
                                           double* out_max_excess);

/*! \brief Handle of a native CPU/CUDA IBUG (Instance-Based Uncertainty for GBDT) inverted leaf index. */
typedef void* IBUGHandle;

/*!
 * \brief Build a native coordinate-compressed CSR inverted leaf index for Instance-Based Tree Uncertainty (IBUG).
 *
 * Concurrent read-only queries (``FLC_IBUGPredict``, ``FLC_IBUGCalibrate``) on the returned handle
 * are thread-safe; callers must ensure no concurrent calls remain active when calling ``FLC_IBUGFree``.
 *
 * \param train_leaves Row-major int32 training leaf indices of shape ``(num_train, num_trees)`` (all >= 0)
 * \param train_labels Training target values of length ``num_train`` (all finite)
 * \param num_train    Number of training rows (>= 1)
 * \param num_trees    Number of trees (>= 1)
 * \param[out] out_handle Output IBUG handle (must be freed with ``FLC_IBUGFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IBUGCreate(const int32_t* train_leaves,
                                    const double* train_labels,
                                    int32_t num_train,
                                    int32_t num_trees,
                                    IBUGHandle* out_handle);

/*!
 * \brief Free a native IBUG handle and any cached GPU buffers.
 *
 * \param handle IBUG handle returned by ``FLC_IBUGCreate`` (safe to pass nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IBUGFree(IBUGHandle handle);

/*!
 * \brief Query an IBUG index on CPU or CUDA to compute conditional predictive means, variances,
 *        and optional Gaussian or non-parametric empirical quantile intervals.
 *
 * \param handle        IBUG handle returned by ``FLC_IBUGCreate``
 * \param test_leaves   Row-major int32 test leaf indices of shape ``(num_test, num_trees)``
 * \param point_preds   Optional base model point predictions of length ``num_test`` (nullptr uses k-neighbor mean)
 * \param num_test      Number of test rows (>= 0)
 * \param num_trees     Number of trees (must match fitted ``num_trees``)
 * \param k             Number of highest-affinity training neighbors in ``[1, num_train]``
 * \param affinity_mode 0 = leaf co-occurrence count, 1 = leaf-size-normalized proximity
 * \param weighted      Non-zero to weight neighbor moments and empirical quantiles by affinity
 * \param gamma         Multiplicative variance calibration factor (>= 0)
 * \param delta         Additive variance calibration floor (>= 0)
 * \param alpha         Miscoverage level in ``(0, 1)`` (used when ``out_lower`` / ``out_upper`` are non-null)
 * \param interval_mode 0 = calibrated Gaussian interval, 1 = non-parametric empirical neighbor quantiles
 * \param use_cuda      Non-zero to run leaf affinity and radix top-k selection on GPU
 * \param gpu_device_id CUDA device ordinal (used when ``use_cuda != 0``)
 * \param[out] out_mean     Optional output predictive mean buffer of length ``num_test`` (may be nullptr)
 * \param[out] out_var      Optional output calibrated variance buffer of length ``num_test`` (may be nullptr)
 * \param[out] out_knn_mean Optional output raw k-neighbor mean buffer of length ``num_test`` (may be nullptr)
 * \param[out] out_knn_var  Optional output raw k-neighbor variance buffer of length ``num_test`` (may be nullptr)
 * \param[out] out_lower    Optional output lower interval bound buffer of length ``num_test`` (must pair with ``out_upper``)
 * \param[out] out_upper    Optional output upper interval bound buffer of length ``num_test`` (must pair with ``out_lower``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IBUGPredict(IBUGHandle handle,
                                     const int32_t* test_leaves,
                                     const double* point_preds,
                                     int32_t num_test,
                                     int32_t num_trees,
                                     int32_t k,
                                     int32_t affinity_mode,
                                     int32_t weighted,
                                     double gamma,
                                     double delta,
                                     double alpha,
                                     int32_t interval_mode,
                                     int32_t use_cuda,
                                     int32_t gpu_device_id,
                                     double* out_mean,
                                     double* out_var,
                                     double* out_knn_mean,
                                     double* out_knn_var,
                                     double* out_lower,
                                     double* out_upper);

/*!
 * \brief Extended variant of ``FLC_IBUGPredict`` with explicit backend selection.
 * \param handle        IBUG handle returned by ``FLC_IBUGCreate``
 * \param test_leaves   Row-major int32 test leaf indices of shape ``(num_test, num_trees)``
 * \param point_preds   Optional base model point predictions of length ``num_test`` (nullptr uses k-neighbor mean)
 * \param num_test      Number of test rows (>= 0)
 * \param num_trees     Number of trees (must match fitted ``num_trees``)
 * \param k             Number of highest-affinity training neighbors in ``[1, num_train]``
 * \param affinity_mode 0 = leaf co-occurrence count, 1 = leaf-size-normalized proximity
 * \param weighted      Non-zero to weight neighbor moments and empirical quantiles by affinity
 * \param gamma         Multiplicative variance calibration factor (>= 0)
 * \param delta         Additive variance calibration floor (>= 0)
 * \param alpha         Miscoverage level in ``(0, 1)``
 * \param interval_mode 0 = calibrated Gaussian interval, 1 = non-parametric empirical neighbor quantiles
 * \param device_mode   -1 = auto (Metal/CUDA if available, else CPU), 0 = CPU, 1 = CUDA, 2 = Apple Metal
 * \param gpu_device_id CUDA device ordinal (used when ``device_mode`` resolves to CUDA)
 * \param[out] out_mean     Optional output predictive mean buffer of length ``num_test``
 * \param[out] out_var      Optional output calibrated variance buffer of length ``num_test``
 * \param[out] out_knn_mean Optional output raw k-neighbor mean buffer of length ``num_test``
 * \param[out] out_knn_var  Optional output raw k-neighbor variance buffer of length ``num_test``
 * \param[out] out_lower    Optional output lower interval bound buffer of length ``num_test``
 * \param[out] out_upper    Optional output upper interval bound buffer of length ``num_test``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IBUGPredictEx(IBUGHandle handle,
                                       const int32_t* test_leaves,
                                       const double* point_preds,
                                       int32_t num_test,
                                       int32_t num_trees,
                                       int32_t k,
                                       int32_t affinity_mode,
                                       int32_t weighted,
                                       double gamma,
                                       double delta,
                                       double alpha,
                                       int32_t interval_mode,
                                       int32_t device_mode,
                                       int32_t gpu_device_id,
                                       double* out_mean,
                                       double* out_var,
                                       double* out_knn_mean,
                                       double* out_knn_var,
                                       double* out_lower,
                                       double* out_upper);

/*!
 * \brief Calibrate IBUG hyperparameters ``(k, gamma, delta)`` on validation data minimizing
 *        Gaussian NLL by computing top-``max(k_grid)`` affinities once and profiling exact MLE
 *        ``gamma(rho)`` over ``rho = delta / gamma``.
 *
 * \param handle          IBUG handle returned by ``FLC_IBUGCreate``
 * \param val_leaves      Row-major int32 validation leaf indices of shape ``(num_val, num_trees)``
 * \param val_labels      Validation labels of length ``num_val`` (all finite)
 * \param val_point_preds Optional base model validation predictions (required when ``use_point_preds != 0``)
 * \param num_val         Number of validation rows (>= 1)
 * \param num_trees       Number of trees (must match fitted ``num_trees``)
 * \param k_grid          Candidate neighbor counts (each in ``[1, num_train]``, length ``num_k``)
 * \param num_k           Number of candidates in ``k_grid`` (>= 1)
 * \param affinity_mode   0 = leaf co-occurrence count, 1 = leaf-size-normalized proximity
 * \param weighted        Non-zero to weight neighbor moments by affinity
 * \param use_point_preds Non-zero to center residuals on ``val_point_preds`` instead of k-neighbor mean
 * \param use_cuda        Non-zero to compute validation leaf affinities on GPU
 * \param gpu_device_id   CUDA device ordinal (used when ``use_cuda != 0``)
 * \param[out] out_best_k     Optimal neighbor count from ``k_grid`` (must be non-null)
 * \param[out] out_best_gamma Optimal multiplicative variance factor >= 0 (must be non-null)
 * \param[out] out_best_delta Optimal additive variance floor >= 0 (must be non-null)
 * \param[out] out_best_nll   Optional achieved validation Gaussian NLL (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IBUGCalibrate(IBUGHandle handle,
                                       const int32_t* val_leaves,
                                       const double* val_labels,
                                       const double* val_point_preds,
                                       int32_t num_val,
                                       int32_t num_trees,
                                       const int32_t* k_grid,
                                       int32_t num_k,
                                       int32_t affinity_mode,
                                       int32_t weighted,
                                       int32_t use_point_preds,
                                       int32_t use_cuda,
                                       int32_t gpu_device_id,
                                       int32_t* out_best_k,
                                       double* out_best_gamma,
                                       double* out_best_delta,
                                       double* out_best_nll);

/*!
 * \brief Extended variant of ``FLC_IBUGCalibrate`` with explicit backend selection.
 * \param handle          IBUG handle returned by ``FLC_IBUGCreate``
 * \param val_leaves      Row-major int32 validation leaf indices of shape ``(num_val, num_trees)``
 * \param val_labels      Validation labels of length ``num_val`` (all finite)
 * \param val_point_preds Optional base model validation predictions (required when ``use_point_preds != 0``)
 * \param num_val         Number of validation rows (>= 1)
 * \param num_trees       Number of trees (must match fitted ``num_trees``)
 * \param k_grid          Candidate neighbor counts (each in ``[1, num_train]``, length ``num_k``)
 * \param num_k           Number of candidates in ``k_grid`` (>= 1)
 * \param affinity_mode   0 = leaf co-occurrence count, 1 = leaf-size-normalized proximity
 * \param weighted        Non-zero to weight neighbor moments by affinity
 * \param use_point_preds Non-zero to center residuals on ``val_point_preds`` instead of k-neighbor mean
 * \param device_mode     -1 = auto (Metal/CUDA if available, else CPU), 0 = CPU, 1 = CUDA, 2 = Apple Metal
 * \param gpu_device_id   CUDA device ordinal (used when ``device_mode`` resolves to CUDA)
 * \param[out] out_best_k     Optimal neighbor count from ``k_grid``
 * \param[out] out_best_gamma Optimal multiplicative variance factor >= 0
 * \param[out] out_best_delta Optimal additive variance floor >= 0
 * \param[out] out_best_nll   Optional achieved validation Gaussian NLL
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_IBUGCalibrateEx(IBUGHandle handle,
                                         const int32_t* val_leaves,
                                         const double* val_labels,
                                         const double* val_point_preds,
                                         int32_t num_val,
                                         int32_t num_trees,
                                         const int32_t* k_grid,
                                         int32_t num_k,
                                         int32_t affinity_mode,
                                         int32_t weighted,
                                         int32_t use_point_preds,
                                         int32_t device_mode,
                                         int32_t gpu_device_id,
                                         int32_t* out_best_k,
                                         double* out_best_gamma,
                                         double* out_best_delta,
                                         double* out_best_nll);

/*! \brief Handle of a native CPU/CUDA Explainable Boosting Machine (EBM / GA2M) glass-box model. */
typedef void* EBMHandle;

/*!
 * \brief Fit a native CPU/CUDA Explainable Boosting Machine (EBM / GA2M) glass-box model.
 *
 * Concurrent read-only queries (``FLC_EBMPredict``, ``FLC_EBMExplainLocal``, metadata/term getters,
 * and serialization) on the returned handle are thread-safe; callers must ensure no concurrent calls
 * remain active when calling ``FLC_EBMFree``.
 *
 * \param data_row_major             Dense row-major float32 feature matrix of shape ``(nrow, ncol)``
 * \param labels                     Target values of length ``nrow``
 * \param weights                    Optional non-negative sample weights of length ``nrow`` (may be nullptr)
 * \param nrow                       Number of training rows (> 0)
 * \param ncol                       Number of features (> 0)
 * \param objective                  0 = regression (L2), 1 = binary logloss, 2 = multiclass softmax
 * \param num_class                  1 for regression/binary, >= 2 for multiclass
 * \param max_bins                   Max main-effect bins per feature including missing bin in ``[2, 256]``
 * \param max_interaction_bins       Max interaction bins per feature including missing bin in ``[2, 32]``
 * \param outer_bags                 Number of outer bagging models (>= 1)
 * \param validation_size            Validation split fraction per outer bag in ``[0, 1)``
 * \param max_rounds                 Maximum cyclic boosting rounds for 1D main effects (>= 0)
 * \param max_interaction_rounds     Maximum cyclic boosting rounds for 2D interactions (>= 0)
 * \param early_stopping_rounds      Early stopping patience rounds (<= 0 disables early stopping)
 * \param learning_rate              Main-effect boosting learning rate (> 0)
 * \param interaction_learning_rate  Interaction boosting learning rate (> 0)
 * \param max_leaves                 Max leaves per 1D tree in ``[2, 256]``
 * \param max_interaction_leaves     Max leaves per 2D interaction tree in ``[2, 256]``
 * \param min_samples_leaf           Minimum samples per leaf (>= 1)
 * \param min_hessian_leaf           Minimum sum of hessians per leaf (>= 0)
 * \param l2_reg                     L2 leaf regularisation parameter (>= 0)
 * \param max_interactions           Number of top FAST-detected pairwise interactions (>= 0)
 * \param shuffle_features           Non-zero to randomly permute term order each cyclic round
 * \param purify                     Non-zero to run exact f-ANOVA purification on shape tables
 * \param use_cuda                   Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param gpu_device_id              GPU device ordinal (used when ``use_cuda != 0``)
 * \param seed                       Deterministic PRNG seed
 * \param num_threads                CPU OpenMP threads (<= 0 uses default)
 * \param is_categorical             Optional length-``ncol`` int8 flags (0 = numerical, 1 = categorical; may be nullptr)
 * \param monotone_constraints       Optional length-``ncol`` int8 flags in ``{-1, 0, +1}`` (may be nullptr)
 * \param explicit_interaction_pairs Optional flat array of ``2 * num_explicit_interactions`` feature index pairs
 * \param num_explicit_interactions  Number of explicit interaction pairs (0 uses FAST auto-detection)
 * \param[out] out_handle            Output EBM handle (must be freed with ``FLC_EBMFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMFit(const float* data_row_major,
                                const double* labels,
                                const double* weights,
                                int64_t nrow,
                                int32_t ncol,
                                int32_t objective,
                                int32_t num_class,
                                int32_t max_bins,
                                int32_t max_interaction_bins,
                                int32_t outer_bags,
                                double validation_size,
                                int32_t max_rounds,
                                int32_t max_interaction_rounds,
                                int32_t early_stopping_rounds,
                                double learning_rate,
                                double interaction_learning_rate,
                                int32_t max_leaves,
                                int32_t max_interaction_leaves,
                                int32_t min_samples_leaf,
                                double min_hessian_leaf,
                                double l2_reg,
                                int32_t max_interactions,
                                int32_t shuffle_features,
                                int32_t purify,
                                int32_t use_cuda,
                                int32_t gpu_device_id,
                                uint64_t seed,
                                int32_t num_threads,
                                const int8_t* is_categorical,
                                const int8_t* monotone_constraints,
                                const int32_t* explicit_interaction_pairs,
                                int32_t num_explicit_interactions,
                                EBMHandle* out_handle);

/*!
 * \brief Free a native EBM handle.
 *
 * \param handle EBM handle returned by ``FLC_EBMFit`` or ``FLC_EBMLoadFrom*`` (safe to pass nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMFree(EBMHandle handle);

/*!
 * \brief Predict raw scores or probabilities from a fitted EBM model on CPU or CUDA.
 *
 * \param handle         EBM handle
 * \param data_row_major Dense row-major float32 feature matrix of shape ``(nrow, ncol)``
 * \param nrow           Number of rows (>= 0)
 * \param ncol           Number of features (must match fitted model)
 * \param raw_score      Non-zero for raw additive margins; 0 applies sigmoid/softmax link
 * \param use_cuda       Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param gpu_device_id  GPU device ordinal (used when ``use_cuda != 0``)
 * \param num_threads    CPU OpenMP threads (<= 0 uses default)
 * \param[out] out_preds Output buffer of length ``nrow * num_score_cols``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMPredict(EBMHandle handle,
                                    const float* data_row_major,
                                    int64_t nrow,
                                    int32_t ncol,
                                    int32_t raw_score,
                                    int32_t use_cuda,
                                    int32_t gpu_device_id,
                                    int32_t num_threads,
                                    double* out_preds);

/*!
 * \brief Compute exact per-term local additive explanations for an EBM model on CPU or CUDA.
 *
 * \param handle            EBM handle
 * \param data_row_major    Dense row-major float32 feature matrix of shape ``(nrow, ncol)``
 * \param nrow              Number of rows (>= 0)
 * \param ncol              Number of features (must match fitted model)
 * \param use_cuda          Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param gpu_device_id     GPU device ordinal (used when ``use_cuda != 0``)
 * \param num_threads       CPU OpenMP threads (<= 0 uses default)
 * \param[out] out_contribs Output buffer of length ``nrow * num_terms * num_score_cols``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMExplainLocal(EBMHandle handle,
                                         const float* data_row_major,
                                         int64_t nrow,
                                         int32_t ncol,
                                         int32_t use_cuda,
                                         int32_t gpu_device_id,
                                         int32_t num_threads,
                                         double* out_contribs);

/*!
 * \brief Query top-level metadata and intercept vectors from a fitted EBM model.
 *
 * \param handle                 EBM handle
 * \param[out] out_objective     Optional output objective code (may be nullptr)
 * \param[out] out_num_features  Optional output feature count (may be nullptr)
 * \param[out] out_num_class     Optional output class count (may be nullptr)
 * \param[out] out_num_score_cols Optional output score column count (may be nullptr)
 * \param[out] out_outer_bags    Optional output outer bag count (may be nullptr)
 * \param[out] out_num_terms     Optional output total additive term count (may be nullptr)
 * \param[out] out_intercept     Optional output intercept array of length ``num_score_cols`` (may be nullptr)
 * \param[out] out_intercept_std Optional output intercept outer-bag std array of length ``num_score_cols`` (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMGetMetadata(EBMHandle handle,
                                        int32_t* out_objective,
                                        int32_t* out_num_features,
                                        int32_t* out_num_class,
                                        int32_t* out_num_score_cols,
                                        int32_t* out_outer_bags,
                                        int32_t* out_num_terms,
                                        double* out_intercept,
                                        double* out_intercept_std);

/*!
 * \brief Query feature binning metadata, bin edges/categories, and main-to-interaction map.
 *
 * \param handle                 EBM handle
 * \param feature_idx            Feature index in ``[0, num_features)``
 * \param[out] out_is_categorical Optional output categorical flag (may be nullptr)
 * \param[out] out_num_main_bins  Optional output main bin count (may be nullptr)
 * \param[out] out_num_inter_bins Optional output interaction bin count (may be nullptr)
 * \param[out] out_num_edges      Optional output length of ``bin_edges`` (may be nullptr)
 * \param[out] out_edges          Optional output buffer of length ``num_edges`` (may be nullptr)
 * \param[out] out_main_to_inter  Optional output buffer of length ``num_main_bins`` (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMGetFeatureBinning(EBMHandle handle,
                                              int32_t feature_idx,
                                              int32_t* out_is_categorical,
                                              int32_t* out_num_main_bins,
                                              int32_t* out_num_inter_bins,
                                              int32_t* out_num_edges,
                                              double* out_edges,
                                              uint8_t* out_main_to_inter);

/*!
 * \brief Query global shape table, outer-bag standard deviations, bin weights, and importance for a term.
 *
 * \param handle              EBM handle
 * \param term_idx            Term index in ``[0, num_terms)``
 * \param[out] out_arity      Optional output term arity (1 or 2; may be nullptr)
 * \param[out] out_features   Optional output feature index buffer of length ``arity`` (may be nullptr)
 * \param[out] out_bin_dims   Optional output bin dimension buffer of length ``arity`` (may be nullptr)
 * \param[out] out_num_cells  Optional output total cell count (may be nullptr)
 * \param[out] out_importance Optional output global term importance (may be nullptr)
 * \param[out] out_scores     Optional output shape scores buffer of length ``num_cells * num_score_cols`` (may be nullptr)
 * \param[out] out_stds       Optional output outer-bag std buffer of length ``num_cells * num_score_cols`` (may be nullptr)
 * \param[out] out_bin_weights Optional output training weight buffer of length ``num_cells`` (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMGetTerm(EBMHandle handle,
                                    int32_t term_idx,
                                    int32_t* out_arity,
                                    int32_t* out_features,
                                    int32_t* out_bin_dims,
                                    int32_t* out_num_cells,
                                    double* out_importance,
                                    double* out_scores,
                                    double* out_stds,
                                    double* out_bin_weights);

/*!
 * \brief Serialize a fitted EBM model to a binary file.
 *
 * \param handle   EBM handle
 * \param filename Destination file path
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMSaveToFile(EBMHandle handle, const char* filename);

/*!
 * \brief Serialize a fitted EBM model to an in-memory binary buffer (pass ``buffer_len == 0`` to query size).
 *        Returns ``-1`` if ``0 < buffer_len < *out_len``.
 *
 * \param handle         EBM handle
 * \param buffer_len     Capacity of ``out_buffer`` in bytes (0 to query required size)
 * \param[out] out_len   Required serialized byte length
 * \param[out] out_buffer Destination buffer (required when ``buffer_len > 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMSaveToBuffer(EBMHandle handle,
                                         int64_t buffer_len,
                                         int64_t* out_len,
                                         char* out_buffer);

/*!
 * \brief Load a serialized EBM model from a binary file.
 *
 * \param filename        Source file path
 * \param[out] out_handle Output EBM handle (must be freed with ``FLC_EBMFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMLoadFromFile(const char* filename, EBMHandle* out_handle);

/*!
 * \brief Load a serialized EBM model from an in-memory binary buffer.
 *
 * \param buffer          Serialized bytes
 * \param buffer_len      Length of ``buffer`` in bytes
 * \param[out] out_handle Output EBM handle (must be freed with ``FLC_EBMFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMLoadFromBuffer(const char* buffer,
                                           int64_t buffer_len,
                                           EBMHandle* out_handle);

/*!
 * \brief Attach optional feature names and class labels to a fitted EBM handle before serialization.
 *        Must be called only when no concurrent read calls are active on ``handle``.
 *
 * \param handle            EBM handle
 * \param feature_names     Optional array of ``num_feature_names`` NUL-terminated UTF-8 strings
 * \param num_feature_names 0 or ``num_features``
 * \param class_label_type  0=none, 1=int64, 2=float64, 3=str, 4=bool
 * \param class_labels      Optional array of ``num_class_labels`` NUL-terminated UTF-8 strings
 * \param num_class_labels  0 or number of classes (2 for binary, ``num_class`` for multiclass)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMSetMetadataStrings(EBMHandle handle,
                                               const char* const* feature_names,
                                               int32_t num_feature_names,
                                               int32_t class_label_type,
                                               const char* const* class_labels,
                                               int32_t num_class_labels);

/*!
 * \brief Query optional feature names and class labels stored on an EBM handle.
 *        Strings are returned concatenated with NUL terminators (feature names first, then class labels).
 *        Pass ``buffer_len == 0`` to query required length; returns ``-1`` if ``0 < buffer_len < *out_required_len``.
 *
 * \param handle                     EBM handle
 * \param[out] out_num_feature_names Optional count of stored feature names (may be nullptr)
 * \param[out] out_class_label_type  Optional class label type tag (may be nullptr)
 * \param[out] out_num_class_labels  Optional count of stored class labels (may be nullptr)
 * \param buffer_len                 Capacity of ``out_buffer`` in bytes (0 to query size)
 * \param[out] out_required_len      Optional required byte length (may be nullptr)
 * \param[out] out_buffer            Destination buffer (required when ``buffer_len > 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_EBMGetMetadataStrings(EBMHandle handle,
                                               int32_t* out_num_feature_names,
                                               int32_t* out_class_label_type,
                                               int32_t* out_num_class_labels,
                                               int64_t buffer_len,
                                               int64_t* out_required_len,
                                               char* out_buffer);

/*! \brief Opaque handle for a fitted Random Survival Forest model. */
typedef void* SurvivalForestHandle;

/*!
 * \brief Fit a CPU or CUDA Random Survival Forest (Ishwaran et al., 2008).
 *
 * \param data_row_major     Row-major float32 feature matrix of shape ``[nrow, ncol]``
 * \param nrow               Number of rows
 * \param ncol               Number of features
 * \param time               Non-negative survival/censoring times of length ``nrow``
 * \param event              Binary event indicators (1=event, 0=right-censored) of length ``nrow``
 * \param sample_weight      Optional non-negative row weights of length ``nrow`` (may be nullptr)
 * \param num_trees          Number of survival trees
 * \param max_depth          Maximum tree depth in ``[1, 20]``
 * \param max_leaves         Maximum leaves per tree
 * \param max_bins           Maximum finite quantile bins per feature in ``[2, 255]``
 * \param max_time_grid      Maximum knots in leaf CHF/survival curves (0 = all unique event times up to cap)
 * \param min_samples_leaf   Minimum weighted sample count per leaf
 * \param min_events_leaf    Minimum weighted event count per leaf
 * \param criterion          Split criterion: 0=logrank, 1=logrank_score, 2=breslow
 * \param bootstrap          1=bootstrap with replacement (size N), 0=subsample without replacement
 * \param subsample_fraction Subsample fraction in ``(0, 1]`` when ``bootstrap == 0``
 * \param colsample_fraction Feature subsample fraction (0 = default ``sqrt(P) / P``, else ``(0, 1]``)
 * \param honest             1=disjoint structure/estimation split per tree, 0=standard
 * \param honest_fraction    Estimation-set fraction in ``(0, 1)`` when ``honest == 1``
 * \param compute_oob        1=compute OOB mortality risk and OOB Harrell C-index, 0=skip
 * \param use_cuda           Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param gpu_device_id      CUDA device index (>= 0)
 * \param seed               Deterministic 64-bit random seed
 * \param num_threads        CPU OpenMP thread count (<= 0 uses Falcata default)
 * \param[out] out_handle    Output handle (must be freed with ``FLC_SurvivalForestFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestFit(const float* data_row_major,
                                           int64_t nrow,
                                           int32_t ncol,
                                           const double* time,
                                           const uint8_t* event,
                                           const double* sample_weight,
                                           int32_t num_trees,
                                           int32_t max_depth,
                                           int32_t max_leaves,
                                           int32_t max_bins,
                                           int32_t max_time_grid,
                                           int32_t min_samples_leaf,
                                           int32_t min_events_leaf,
                                           int32_t criterion,
                                           int32_t bootstrap,
                                           double subsample_fraction,
                                           double colsample_fraction,
                                           int32_t honest,
                                           double honest_fraction,
                                           int32_t compute_oob,
                                           int32_t use_cuda,
                                           int32_t gpu_device_id,
                                           uint64_t seed,
                                           int32_t num_threads,
                                           SurvivalForestHandle* out_handle);

/*!
 * \brief Extended Survival Forest fit supporting maxstat parameters and multi-omics feature blocks (blockForest).
 */
FALCATA_C_EXPORT int FLC_SurvivalForestFitEx(const float* data_row_major,
                                             int64_t nrow,
                                             int32_t ncol,
                                             const double* time,
                                             const uint8_t* event,
                                             const double* sample_weight,
                                             int32_t num_trees,
                                             int32_t max_depth,
                                             int32_t max_leaves,
                                             int32_t max_bins,
                                             int32_t max_time_grid,
                                             int32_t min_samples_leaf,
                                             int32_t min_events_leaf,
                                             int32_t criterion,
                                             int32_t bootstrap,
                                             double subsample_fraction,
                                             double colsample_fraction,
                                             int32_t honest,
                                             double honest_fraction,
                                             int32_t compute_oob,
                                             int32_t use_cuda,
                                             int32_t gpu_device_id,
                                             uint64_t seed,
                                             int32_t num_threads,
                                             double maxstat_minprop,
                                             double maxstat_alpha,
                                             const int32_t* feature_blocks,
                                             int32_t num_blocks,
                                             const double* block_weights,
                                             const int32_t* block_mtry,
                                             SurvivalForestHandle* out_handle);

/*!
 * \brief Free a fitted Random Survival Forest handle. Caller must hold exclusive ownership
 *        (no concurrent prediction, metadata, or serialization calls may be active).
 *
 * \param handle SurvivalForestHandle (nullptr is a no-op)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestFree(SurvivalForestHandle handle);

/*!
 * \brief Predict scalar ensemble mortality risk scores (higher = higher risk / shorter survival).
 *
 * \param handle         SurvivalForestHandle
 * \param data_row_major Row-major float32 feature matrix of shape ``[nrow, ncol]``
 * \param nrow           Number of rows
 * \param ncol           Number of features
 * \param use_cuda       Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param num_threads    CPU OpenMP thread count (<= 0 uses default)
 * \param[out] out_risk  Output risk scores of length ``nrow``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestPredictRisk(SurvivalForestHandle handle,
                                                   const float* data_row_major,
                                                   int64_t nrow,
                                                   int32_t ncol,
                                                   int32_t use_cuda,
                                                   int32_t num_threads,
                                                   double* out_risk);

/*!
 * \brief Predict ensemble Nelson-Aalen Cumulative Hazard Function on ``time_grid``.
 *
 * \param handle         SurvivalForestHandle
 * \param data_row_major Row-major float32 feature matrix of shape ``[nrow, ncol]``
 * \param nrow           Number of rows
 * \param ncol           Number of features
 * \param use_cuda       Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param num_threads    CPU OpenMP thread count (<= 0 uses default)
 * \param[out] out_chf   Row-major output array of shape ``[nrow, num_times]``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestPredictCHF(SurvivalForestHandle handle,
                                                  const float* data_row_major,
                                                  int64_t nrow,
                                                  int32_t ncol,
                                                  int32_t use_cuda,
                                                  int32_t num_threads,
                                                  double* out_chf);

/*!
 * \brief Predict ensemble Kaplan-Meier Survival Function ``S(t | x)`` on ``time_grid``.
 *
 * \param handle         SurvivalForestHandle
 * \param data_row_major Row-major float32 feature matrix of shape ``[nrow, ncol]``
 * \param nrow           Number of rows
 * \param ncol           Number of features
 * \param use_cuda       Device mode: 0 = CPU, 1 = CUDA GPU, 2 = Metal GPU, 3 = auto (CUDA -> Metal -> CPU)
 * \param num_threads    CPU OpenMP thread count (<= 0 uses default)
 * \param[out] out_surv  Row-major output array of shape ``[nrow, num_times]``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestPredictSurvival(SurvivalForestHandle handle,
                                                       const float* data_row_major,
                                                       int64_t nrow,
                                                       int32_t ncol,
                                                       int32_t use_cuda,
                                                       int32_t num_threads,
                                                       double* out_surv);

/*!
 * \brief Query metadata, evaluation time grid, feature importances, and OOB results of a fitted SurvivalForest.
 *
 * \param handle                       SurvivalForestHandle
 * \param[out] out_num_trees           Optional number of trees
 * \param[out] out_num_features        Optional number of features
 * \param[out] out_num_times           Optional length of evaluation time grid
 * \param[out] out_num_leaves_total    Optional total leaves across all trees
 * \param[out] out_has_oob             Optional 1 if OOB predictions were computed, else 0
 * \param[out] out_oob_len             Optional length of ``oob_risk``
 * \param[out] out_oob_c_index         Optional OOB Harrell's C-index (NaN if unavailable)
 * \param[out] out_time_grid           Optional buffer of length ``num_times``
 * \param[out] out_feature_importances Optional buffer of length ``num_features``
 * \param[out] out_oob_risk            Optional buffer of length ``oob_len``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestGetInfo(SurvivalForestHandle handle,
                                               int32_t* out_num_trees,
                                               int32_t* out_num_features,
                                               int32_t* out_num_times,
                                               int32_t* out_num_leaves_total,
                                               int32_t* out_has_oob,
                                               int32_t* out_oob_len,
                                               double* out_oob_c_index,
                                               double* out_time_grid,
                                               double* out_feature_importances,
                                               double* out_oob_risk);

/*!
 * \brief Query the training configuration stored on a fitted or deserialized SurvivalForest handle.
 *
 * \param handle                     SurvivalForestHandle
 * \param[out] out_num_trees         Optional number of trees
 * \param[out] out_max_depth         Optional max tree depth
 * \param[out] out_max_leaves        Optional max leaves per tree
 * \param[out] out_max_bins          Optional max quantile bins per feature
 * \param[out] out_max_time_grid     Optional max evaluation time grid cap
 * \param[out] out_min_samples_leaf  Optional min weighted samples per leaf
 * \param[out] out_min_events_leaf   Optional min weighted events per leaf
 * \param[out] out_criterion         Optional split criterion (0=logrank, 1=logrank_score, 2=breslow)
 * \param[out] out_bootstrap         Optional bootstrap flag (0 or 1)
 * \param[out] out_subsample_fraction Optional subsample fraction
 * \param[out] out_colsample_fraction Optional feature subsample fraction (0=auto sqrt)
 * \param[out] out_honest            Optional honest flag (0 or 1)
 * \param[out] out_honest_fraction   Optional honest estimation fraction
 * \param[out] out_has_oob           Optional OOB availability flag (0 or 1)
 * \param[out] out_seed              Optional 64-bit random seed
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestGetConfig(SurvivalForestHandle handle,
                                                 int32_t* out_num_trees,
                                                 int32_t* out_max_depth,
                                                 int32_t* out_max_leaves,
                                                 int32_t* out_max_bins,
                                                 int32_t* out_max_time_grid,
                                                 int32_t* out_min_samples_leaf,
                                                 int32_t* out_min_events_leaf,
                                                 int32_t* out_criterion,
                                                 int32_t* out_bootstrap,
                                                 double* out_subsample_fraction,
                                                 double* out_colsample_fraction,
                                                 int32_t* out_honest,
                                                 double* out_honest_fraction,
                                                 int32_t* out_has_oob,
                                                 uint64_t* out_seed);

/*!
 * \brief Attach optional feature names to a fitted SurvivalForest handle before serialization.
 *
 * \param handle            SurvivalForestHandle
 * \param feature_names     Array of ``num_feature_names`` NUL-terminated UTF-8 strings
 * \param num_feature_names 0 or ``num_features``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestSetFeatureNames(SurvivalForestHandle handle,
                                                       const char* const* feature_names,
                                                       int32_t num_feature_names);

/*!
 * \brief Query optional feature names stored on a SurvivalForest handle (NUL-separated).
 *
 * \param handle                     SurvivalForestHandle
 * \param[out] out_num_feature_names Optional count of stored names
 * \param buffer_len                 Capacity of ``out_buffer`` in bytes (0 to query required size)
 * \param[out] out_required_len      Optional required byte length
 * \param[out] out_buffer            Destination buffer (required when ``buffer_len > 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestGetFeatureNames(SurvivalForestHandle handle,
                                                       int32_t* out_num_feature_names,
                                                       int64_t buffer_len,
                                                       int64_t* out_required_len,
                                                       char* out_buffer);

/*!
 * \brief Serialize a fitted SurvivalForest model to a binary file ("FLSF" v1 format).
 *
 * \param handle   SurvivalForestHandle
 * \param filename Destination file path
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestSaveToFile(SurvivalForestHandle handle,
                                                  const char* filename);

/*!
 * \brief Serialize a fitted SurvivalForest model to an in-memory binary buffer (pass ``buffer_len == 0`` to query size).
 *
 * \param handle         SurvivalForestHandle
 * \param buffer_len     Capacity of ``out_buffer`` in bytes (0 to query size)
 * \param[out] out_len   Required serialized byte length
 * \param[out] out_buffer Destination buffer (required when ``buffer_len > 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestSaveToBuffer(SurvivalForestHandle handle,
                                                    int64_t buffer_len,
                                                    int64_t* out_len,
                                                    char* out_buffer);

/*!
 * \brief Load a serialized SurvivalForest model from a binary file.
 *
 * \param filename        Source file path
 * \param gpu_device_id   CUDA device index for lazy GPU prediction upload
 * \param[out] out_handle Output handle (must be freed with ``FLC_SurvivalForestFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestLoadFromFile(const char* filename,
                                                    int32_t gpu_device_id,
                                                    SurvivalForestHandle* out_handle);

/*!
 * \brief Load a serialized SurvivalForest model from an in-memory binary buffer.
 *
 * \param buffer          Serialized bytes
 * \param buffer_len      Length of ``buffer`` in bytes
 * \param gpu_device_id   CUDA device index for lazy GPU prediction upload
 * \param[out] out_handle Output handle (must be freed with ``FLC_SurvivalForestFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalForestLoadFromBuffer(const char* buffer,
                                                      int64_t buffer_len,
                                                      int32_t gpu_device_id,
                                                      SurvivalForestHandle* out_handle);

/*!
 * \brief Compute exact O(N log N) Harrell's Concordance Index (higher risk = shorter survival).
 *        Follows Harrell / scikit-survival tie conventions: tied (event, censored) pairs at the
 *        same time are comparable (censored outlives event); tied (event, event) pairs are excluded.
 *
 * \param time           Non-negative survival/censoring times of length ``nrow``
 * \param event          Binary event indicators (1=event, 0=censored) of length ``nrow``
 * \param risk_score     Finite predicted risk scores of length ``nrow``
 * \param sample_weight  Optional non-negative sample weights (may be nullptr)
 * \param nrow           Number of observations
 * \param[out] out_c_index Output C-index in ``[0, 1]`` (0.5 if no comparable pairs)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalConcordanceIndex(const double* time,
                                                  const uint8_t* event,
                                                  const double* risk_score,
                                                  const double* sample_weight,
                                                  int64_t nrow,
                                                  double* out_c_index);

/*!
 * \brief Compute Graf et al. (1999) IPCW Integrated Brier Score across ``time_grid``.
 *
 * \param train_time  Training survival times of length ``nrow_train`` (used for censoring KM ``G(t)``)
 * \param train_event Training event indicators of length ``nrow_train``
 * \param nrow_train  Number of training rows
 * \param test_time   Test survival times of length ``nrow_test``
 * \param test_event  Test event indicators of length ``nrow_test``
 * \param nrow_test   Number of test rows
 * \param surv_probs  Row-major predicted survival probabilities ``[nrow_test, num_times]``
 * \param time_grid   Strictly increasing evaluation times of length ``num_times``
 * \param num_times   Number of time grid points
 * \param[out] out_ibs Output Integrated Brier Score
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalIntegratedBrierScore(const double* train_time,
                                                      const uint8_t* train_event,
                                                      int64_t nrow_train,
                                                      const double* test_time,
                                                      const uint8_t* test_event,
                                                      int64_t nrow_test,
                                                      const double* surv_probs,
                                                      const double* time_grid,
                                                      int32_t num_times,
                                                      double* out_ibs);

/*!
 * \brief Compute exact O(N log N) Uno et al. (2011) IPCW Concordance Index.
 *
 * \param train_time   Training survival times of length ``nrow_train`` (used for censoring KM ``G(t)``)
 * \param train_event  Training event indicators (1=event, 0=censored) of length ``nrow_train``
 * \param nrow_train   Number of training rows
 * \param test_time    Test survival times of length ``nrow_test``
 * \param test_event   Test event indicators (1=event, 0=censored) of length ``nrow_test``
 * \param risk_score   Finite predicted risk scores of length ``nrow_test``
 * \param nrow_test    Number of test rows
 * \param tau          Truncation time (<= 0 or NaN disables truncation)
 * \param[out] out_c_index Output IPCW C-index in ``[0, 1]`` (0.5 if no comparable pairs)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalUnoConcordanceIndex(const double* train_time,
                                                     const uint8_t* train_event,
                                                     int64_t nrow_train,
                                                     const double* test_time,
                                                     const uint8_t* test_event,
                                                     const double* risk_score,
                                                     int64_t nrow_test,
                                                     double tau,
                                                     double* out_c_index);

/*!
 * \brief Compute Breslow cumulative baseline hazard H_0(t) from Cox log-risk predictions.
 * Pass ``out_time_grid == nullptr`` / ``out_baseline_chf == nullptr`` to query ``*out_num_times``.
 *
 * \param train_time       Training survival times of length ``nrow_train``
 * \param train_event      Training event indicators (1=event, 0=censored) of length ``nrow_train``
 * \param train_log_risk   Training log-risk predictions of length ``nrow_train``
 * \param sample_weight    Optional non-negative sample weights of length ``nrow_train`` (may be nullptr)
 * \param nrow_train       Number of training rows
 * \param max_time_grid    Maximum number of time grid points (<= 0 keeps all unique event times)
 * \param buffer_len       Allocated length of ``out_time_grid`` and ``out_baseline_chf``
 * \param[out] out_num_times    Number of unique event times written (or required when querying)
 * \param[out] out_time_grid    Output unique event times of length ``*out_num_times`` (may be nullptr)
 * \param[out] out_baseline_chf Output Breslow cumulative baseline hazard of length ``*out_num_times`` (may be nullptr)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_SurvivalBreslowBaseline(const double* train_time,
                                                 const uint8_t* train_event,
                                                 const double* train_log_risk,
                                                 const double* sample_weight,
                                                 int64_t nrow_train,
                                                 int32_t max_time_grid,
                                                 int32_t buffer_len,
                                                 int32_t* out_num_times,
                                                 double* out_time_grid,
                                                 double* out_baseline_chf);

/* ============================================================================
 * Native CPU & CUDA Categorical-Set Forest (arXiv:2009.09991)
 * ============================================================================ */

/*! \brief Opaque handle to a fitted CatSetForest model. */
typedef void* CatSetForestHandle;

/*!
 * \brief Fit a native CPU or CUDA Categorical-Set decision forest (GBDT or RF)
 *        supporting mixed dense numerical features and multi-valued CSR categorical-set features.
 *
 * \param num_data_row_major   Optional row-major float32 matrix ``[nrow, num_num_features]`` (nullptr if ``num_num_features == 0``)
 * \param nrow                 Number of training observations (``>= 1``)
 * \param num_num_features     Number of dense numerical features (``>= 0``)
 * \param set_offsets          Array of ``num_set_features`` pointers, each CSR offsets of length ``nrow + 1``
 * \param set_tokens           Array of ``num_set_features`` pointers, each int32 token IDs of length ``offsets[nrow]``
 * \param set_vocab_sizes      Array of ``num_set_features`` positive vocabulary sizes
 * \param num_set_features     Number of categorical-set features (``>= 0``)
 * \param label                Target vector of length ``nrow``
 * \param sample_weight        Optional non-negative sample weights of length ``nrow`` (may be nullptr)
 * \param objective            ``0`` = regression (L2), ``1`` = binary (logloss), ``2`` = multiclass (softmax)
 * \param boosting_type        ``0`` = gbdt, ``1`` = rf
 * \param num_class            Number of classes (``>= 2`` for multiclass, ``1`` otherwise)
 * \param num_trees            Number of boosting rounds (GBDT) or trees (RF)
 * \param max_depth            Maximum tree depth in ``[1, 32]``
 * \param max_leaves           Maximum leaves per tree (``>= 2``)
 * \param max_bins             Maximum quantile bins for numerical features in ``[2, 255]``
 * \param min_samples_leaf     Minimum effective samples per child leaf (``>= 1``)
 * \param min_sum_hessian_leaf Minimum sum of hessians per child leaf (``>= 0``)
 * \param min_gain_to_split    Minimum split gain threshold (``>= 0``)
 * \param learning_rate        GBDT shrinkage step size (``> 0``)
 * \param lambda_l1            L1 leaf regularization (``>= 0``)
 * \param lambda_l2            L2 leaf regularization (``>= 0``)
 * \param subsample_fraction   Row sampling fraction in ``(0, 1]``
 * \param colsample_fraction   Feature sampling fraction per tree in ``(0, 1]``
 * \param min_token_count      Minimum rows containing a token in a node to enter candidate pool (``>= 1``)
 * \param max_selected_items   Maximum cardinality of a learned token mask (``0`` = unlimited)
 * \param item_sampling_ratio  Stochastic per-split token subsampling ratio in ``(0, 1]``
 * \param min_item_frequency   Minimum fraction of node rows containing a token in ``[0, 1)``
 * \param use_cuda             Device mode: ``0`` for CPU, ``1`` for CUDA GPU, ``2`` for Metal GPU, ``3`` for auto (CUDA -> Metal -> CPU)
 * \param gpu_device_id        CUDA device index
 * \param seed                 PRNG seed
 * \param num_threads          OpenMP thread count (``<= 0`` for default)
 * \param[out] out_handle      Output handle (must be freed with ``FLC_CatSetForestFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatSetForestFit(const float* num_data_row_major,
                                         int64_t nrow,
                                         int32_t num_num_features,
                                         const int64_t* const* set_offsets,
                                         const int32_t* const* set_tokens,
                                         const int32_t* set_vocab_sizes,
                                         int32_t num_set_features,
                                         const double* label,
                                         const double* sample_weight,
                                         int32_t objective,
                                         int32_t boosting_type,
                                         int32_t num_class,
                                         int32_t num_trees,
                                         int32_t max_depth,
                                         int32_t max_leaves,
                                         int32_t max_bins,
                                         int32_t min_samples_leaf,
                                         double min_sum_hessian_leaf,
                                         double min_gain_to_split,
                                         double learning_rate,
                                         double lambda_l1,
                                         double lambda_l2,
                                         double subsample_fraction,
                                         double colsample_fraction,
                                         int32_t min_token_count,
                                         int32_t max_selected_items,
                                         double item_sampling_ratio,
                                         double min_item_frequency,
                                         int32_t use_cuda,
                                         int32_t gpu_device_id,
                                         uint64_t seed,
                                         int32_t num_threads,
                                         CatSetForestHandle* out_handle);

/*!
 * \brief Free a CatSetForest handle.
 *
 * \param handle CatSetForestHandle (nullptr is a no-op)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatSetForestFree(CatSetForestHandle handle);

/*!
 * \brief Predict with a fitted CatSetForest model on CPU or CUDA.
 *
 * \param handle             CatSetForestHandle
 * \param num_data_row_major Optional row-major float32 matrix ``[nrow, num_num_features]``
 * \param nrow               Number of rows to predict
 * \param num_num_features   Number of numerical features (must match model)
 * \param set_offsets        Array of ``num_set_features`` CSR offset pointers
 * \param set_tokens         Array of ``num_set_features`` CSR token pointers
 * \param set_vocab_sizes    Array of ``num_set_features`` vocabulary sizes
 * \param num_set_features   Number of categorical-set features (must match model)
 * \param raw_score          ``1`` to return raw margin scores, ``0`` for probabilities / regression values
 * \param use_cuda           Device mode: ``0`` for CPU, ``1`` for CUDA GPU, ``2`` for Metal GPU, ``3`` for auto (CUDA -> Metal -> CPU)
 * \param num_threads        OpenMP thread count (``<= 0`` for default)
 * \param[out] out_preds     Output array of length ``nrow`` (or ``nrow * num_class`` for multiclass)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatSetForestPredict(CatSetForestHandle handle,
                                             const float* num_data_row_major,
                                             int64_t nrow,
                                             int32_t num_num_features,
                                             const int64_t* const* set_offsets,
                                             const int32_t* const* set_tokens,
                                             const int32_t* set_vocab_sizes,
                                             int32_t num_set_features,
                                             int32_t raw_score,
                                             int32_t use_cuda,
                                             int32_t num_threads,
                                             double* out_preds);

/*!
 * \brief Query metadata, vocabulary sizes, and normalized gain feature importances of a CatSetForest.
 *
 * \param handle                       CatSetForestHandle
 * \param[out] out_num_trees           Optional output number of trees/rounds
 * \param[out] out_num_num_features    Optional output numerical feature count
 * \param[out] out_num_set_features    Optional output categorical-set feature count
 * \param[out] out_num_class           Optional output number of classes
 * \param[out] out_num_leaves_total    Optional output total leaf count across trees
 * \param[out] out_vocab_sizes         Optional output buffer of length ``num_set_features``
 * \param[out] out_feature_importances Optional output buffer of length ``num_num_features + num_set_features``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatSetForestGetInfo(CatSetForestHandle handle,
                                             int32_t* out_num_trees,
                                             int32_t* out_num_num_features,
                                             int32_t* out_num_set_features,
                                             int32_t* out_num_class,
                                             int32_t* out_num_leaves_total,
                                             int32_t* out_vocab_sizes,
                                             double* out_feature_importances);

/*!
 * \brief Query the training configuration stored on a fitted or deserialized CatSetForest handle.
 *
 * \param handle                       CatSetForestHandle
 * \param[out] out_objective           Optional output objective code
 * \param[out] out_boosting_type       Optional output boosting type code
 * \param[out] out_num_class           Optional output number of classes
 * \param[out] out_num_trees           Optional output number of trees/rounds
 * \param[out] out_max_depth           Optional output max depth
 * \param[out] out_max_leaves          Optional output max leaves
 * \param[out] out_max_bins            Optional output max bins
 * \param[out] out_min_samples_leaf    Optional output min samples per leaf
 * \param[out] out_min_sum_hessian_leaf Optional output min sum hessian per leaf
 * \param[out] out_min_gain_to_split   Optional output min gain to split
 * \param[out] out_learning_rate       Optional output learning rate
 * \param[out] out_lambda_l1           Optional output L1 regularization
 * \param[out] out_lambda_l2           Optional output L2 regularization
 * \param[out] out_subsample_fraction  Optional output subsample fraction
 * \param[out] out_colsample_fraction  Optional output colsample fraction
 * \param[out] out_min_token_count     Optional output min token count
 * \param[out] out_max_selected_items  Optional output max selected items
 * \param[out] out_item_sampling_ratio Optional output item sampling ratio
 * \param[out] out_min_item_frequency  Optional output min item frequency
 * \param[out] out_seed                Optional output seed
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatSetForestGetConfig(CatSetForestHandle handle,
                                               int32_t* out_objective,
                                               int32_t* out_boosting_type,
                                               int32_t* out_num_class,
                                               int32_t* out_num_trees,
                                               int32_t* out_max_depth,
                                               int32_t* out_max_leaves,
                                               int32_t* out_max_bins,
                                               int32_t* out_min_samples_leaf,
                                               double* out_min_sum_hessian_leaf,
                                               double* out_min_gain_to_split,
                                               double* out_learning_rate,
                                               double* out_lambda_l1,
                                               double* out_lambda_l2,
                                               double* out_subsample_fraction,
                                               double* out_colsample_fraction,
                                               int32_t* out_min_token_count,
                                               int32_t* out_max_selected_items,
                                               double* out_item_sampling_ratio,
                                               double* out_min_item_frequency,
                                               uint64_t* out_seed);

/*!
 * \brief Serialize a fitted CatSetForest model to a binary file ("FLCS" v1 format).
 *
 * \param handle   CatSetForestHandle
 * \param filename Destination file path
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatSetForestSaveToFile(CatSetForestHandle handle,
                                                const char* filename);

/*!
 * \brief Serialize a fitted CatSetForest model to an in-memory binary buffer (pass ``buffer_len == 0`` to query size).
 *
 * \param handle      CatSetForestHandle
 * \param[out] buffer Destination buffer (may be nullptr when ``buffer_len == 0``)
 * \param buffer_len  Capacity of ``buffer`` in bytes (``0`` to query required size)
 * \param[out] out_len Required or written byte length
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatSetForestSaveToBuffer(CatSetForestHandle handle,
                                                  char* buffer,
                                                  int64_t buffer_len,
                                                  int64_t* out_len);

/*!
 * \brief Load a serialized CatSetForest model from a binary file.
 *
 * \param filename        Source file path
 * \param gpu_device_id   CUDA device index for GPU prediction
 * \param[out] out_handle Output handle (must be freed with ``FLC_CatSetForestFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatSetForestLoadFromFile(const char* filename,
                                                  int32_t gpu_device_id,
                                                  CatSetForestHandle* out_handle);

/*!
 * \brief Load a serialized CatSetForest model from an in-memory binary buffer.
 *
 * \param buffer          Serialized bytes
 * \param buffer_len      Length of ``buffer`` in bytes
 * \param gpu_device_id   CUDA device index for GPU prediction
 * \param[out] out_handle Output handle (must be freed with ``FLC_CatSetForestFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatSetForestLoadFromBuffer(const char* buffer,
                                                    int64_t buffer_len,
                                                    int32_t gpu_device_id,
                                                    CatSetForestHandle* out_handle);

/*!
 * \brief Attach per-column string token vocabulary metadata to a CatSetForest handle for FLCS serialization.
 *
 * \param handle      CatSetForestHandle
 * \param col_idx     Categorical-set column index in ``[0, num_set_features)``
 * \param is_string   ``1`` if column uses string/object token mapping, ``0`` for integer token IDs
 * \param tokens      Array of ``num_tokens`` NUL-terminated UTF-8 token strings (may be nullptr if ``num_tokens == 0``)
 * \param num_tokens  Number of token strings (``<= vocab_size[col_idx]``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatSetForestSetVocab(CatSetForestHandle handle,
                                              int32_t col_idx,
                                              int32_t is_string,
                                              const char* const* tokens,
                                              int32_t num_tokens);

/*!
 * \brief Query per-column string token vocabulary metadata stored on a CatSetForest handle (NUL-separated).
 *
 * \param handle              CatSetForestHandle
 * \param col_idx             Categorical-set column index in ``[0, num_set_features)``
 * \param[out] out_is_string  Optional output flag (``1`` = string-mapped, ``0`` = integer IDs)
 * \param[out] out_num_tokens Optional output number of stored token strings
 * \param[out] buffer         Destination buffer for NUL-separated UTF-8 tokens (may be nullptr when ``buffer_len == 0``)
 * \param buffer_len          Capacity of ``buffer`` in bytes (``0`` to query required size)
 * \param[out] out_buffer_len Required or written byte length
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_CatSetForestGetVocab(CatSetForestHandle handle,
                                              int32_t col_idx,
                                              int32_t* out_is_string,
                                              int32_t* out_num_tokens,
                                              char* buffer,
                                              int64_t buffer_len,
                                              int64_t* out_buffer_len);

/*!
 * \brief Export a trained booster to synthesisable Verilog-2001, a bit-exact C++
 *        reference header, self-checking testbench + edge-case vectors, and synthesis
 *        scripts (Vivado, Quartus, Yosys+nextpnr).
 *
 * \param handle          Trained BoosterHandle
 * \param options_json    Optional JSON object configuring target, clock_ns, input, frac_bits,
 *                        tolerance, reload, share_comparators, etc. (NULL or "" uses defaults)
 * \param out_dir         Destination directory path
 * \param calib_data      Optional row-major float32 calibration matrix (may be NULL)
 * \param calib_nrow      Number of calibration rows (0 if calib_data is NULL)
 * \param calib_ncol      Number of calibration columns
 * \param report_buf_len  Allocated byte length of out_report_json (0 to skip copying)
 * \param[out] out_report_len Actual report JSON byte length including NUL terminator (may be NULL)
 * \param[out] out_report_json Optional buffer receiving report.json content (may be NULL)
 * \return 0 on success, -1 on error (query FLC_GetLastError())
 */
FALCATA_C_EXPORT int FLC_BoosterExportFpga(BoosterHandle handle,
                                           const char* options_json,
                                           const char* out_dir,
                                           const float* calib_data,
                                           int32_t calib_nrow,
                                           int32_t calib_ncol,
                                           int64_t report_buf_len,
                                           int64_t* out_report_len,
                                           char* out_report_json);

/*!
 * \brief Convenience C ABI entry point matching the Falcata FPGA export design spec.
 *        Equivalent to FLC_BoosterExportFpga with no calibration matrix or report buffer.
 */
FALCATA_C_EXPORT int falcata_export_fpga(BoosterHandle model,
                                         const char* options,
                                         const char* out_dir);

/*! \brief Handle of a pre-binned shared feature matrix for fit_many. */
typedef void* FitManyBinnedHandle;

/*! \brief Handle of retained ensembles returned by FLC_FitManyRun with keep_models=1. */
typedef void* FitManyModelHandle;

/*!
 * \brief Bin a row-major float32 feature matrix once for shared fit_many training.
 *
 * \param x_row_major Row-major float32 feature matrix of shape ``[n_rows, n_features]``
 * \param n_rows      Number of rows
 * \param n_features  Number of features
 * \param max_bin     Maximum number of non-missing bins per feature (``<= 254``)
 * \param num_threads Number of OpenMP threads (``<= 0`` for default)
 * \param[out] out_handle Created binned matrix handle
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitManyBinnedCreate(const float* x_row_major,
                                             int32_t n_rows,
                                             int32_t n_features,
                                             int32_t max_bin,
                                             int32_t num_threads,
                                             FitManyBinnedHandle* out_handle);

/*!
 * \brief Free a FitManyBinnedHandle created by FLC_FitManyBinnedCreate.
 *
 * \param handle Binned matrix handle to release
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitManyBinnedFree(FitManyBinnedHandle handle);

/*!
 * \brief Fit T independent GBDT / RF / Extra-Trees models in one batched call over a shared binned matrix.
 *
 * \param binned_handle          Handle from FLC_FitManyBinnedCreate
 * \param n_models               Number of models ``T`` to train
 * \param y_model_major          Target array in model-major layout ``[T, n_rows]``
 * \param task_types             Optional per-model task codes ``[T]`` (0=regression, 1=binary)
 * \param seeds                  Optional per-model RNG seeds ``[T]``
 * \param feature_mask_indptr    Optional CSR indptr ``[T + 1]`` of per-model allowed features
 * \param feature_mask_indices   Optional CSR indices of allowed features (``>= n_features`` are virtual shadows)
 * \param exclude_feature        Optional single excluded feature per model ``[T]`` (``< 0`` for none)
 * \param n_features_out         Output importance width (``n_features`` or ``2 * n_features``)
 * \param perm_seeds             Optional per-model virtual permutation seeds ``[T]``
 * \param row_weights_mode       Row-weight layout: 0=none, 1=shared ``[n_rows]``, 2=per-model ``[T, n_rows]``
 * \param row_weights            Optional continuous row weights matching ``row_weights_mode``
 * \param n_test                 Number of streaming test rows (0 to skip)
 * \param x_test                 Optional row-major float32 test matrix ``[n_test, n_features]``
 * \param learner_type           Learner: 0=gbdt, 1=rf, 2=extra_trees
 * \param n_estimators           Maximum trees per model
 * \param max_depth              Maximum depth per tree
 * \param min_child_samples      Minimum samples per leaf
 * \param learning_rate          Shrinkage rate for GBDT
 * \param reg_lambda             L2 regularization weight
 * \param min_split_gain         Minimum gain required to split
 * \param subsample              Row subsample fraction in ``(0, 1]``
 * \param bootstrap              Non-zero to sample rows with replacement
 * \param max_features           Features sampled per split (``<= 0`` for sqrt, ``(0,1]`` fraction, ``>1`` count)
 * \param early_stopping_window  OOB rolling improvement window (``<= 0`` disables)
 * \param device_type            Execution device: 0=auto, 1=cpu, 2=cuda, 3=metal
 * \param gpu_device_id          CUDA device ordinal
 * \param num_threads            CPU OpenMP thread count (``<= 0`` for default)
 * \param keep_models            Non-zero to retain trained ensembles in ``out_model_handle``
 * \param max_active_slots       Maximum concurrent GPU model slots (``<= 0`` for auto)
 * \param[out] out_importances_gain     Normalized gain importances ``[T, n_features_out]``
 * \param[out] out_importances_gain_raw Unnormalized gain importances ``[T, n_features_out]``
 * \param[out] out_importances_split    Split-count importances ``[T, n_features_out]``
 * \param[out] out_n_iters              Trees fitted per model ``[T]``
 * \param[out] out_oob_preds            Optional OOB predictions ``[T, n_rows]`` (may be NULL)
 * \param[out] out_train_preds          Optional training predictions ``[T, n_rows]`` (may be NULL)
 * \param[out] out_test_preds           Optional test predictions ``[T, n_test]`` (may be NULL)
 * \param[out] out_peak_gpu_mb          Optional peak GPU memory allocation in MiB (may be NULL)
 * \param[out] out_model_handle         Optional handle for retained ensembles when ``keep_models != 0``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitManyRun(FitManyBinnedHandle binned_handle,
                                    int32_t n_models,
                                    const float* y_model_major,
                                    const int32_t* task_types,
                                    const uint32_t* seeds,
                                    const int32_t* feature_mask_indptr,
                                    const int32_t* feature_mask_indices,
                                    const int32_t* exclude_feature,
                                    int32_t n_features_out,
                                    const uint32_t* perm_seeds,
                                    int32_t row_weights_mode,
                                    const float* row_weights,
                                    int32_t n_test,
                                    const float* x_test,
                                    int32_t learner_type,
                                    int32_t n_estimators,
                                    int32_t max_depth,
                                    int32_t min_child_samples,
                                    double learning_rate,
                                    double reg_lambda,
                                    double min_split_gain,
                                    double subsample,
                                    int32_t bootstrap,
                                    double max_features,
                                    int32_t early_stopping_window,
                                    int32_t device_type,
                                    int32_t gpu_device_id,
                                    int32_t num_threads,
                                    int32_t keep_models,
                                    int32_t max_active_slots,
                                    double* out_importances_gain,
                                    double* out_importances_gain_raw,
                                    double* out_importances_split,
                                    int32_t* out_n_iters,
                                    double* out_oob_preds,
                                    double* out_train_preds,
                                    double* out_test_preds,
                                    double* out_peak_gpu_mb,
                                    FitManyModelHandle* out_model_handle);

/*!
 * \brief Predict with a retained FitManyModelHandle on row-major float32 X[n_rows, n_features].
 *
 * \param model_handle Retained model set handle from FLC_FitManyRun
 * \param x_row_major  Row-major float32 feature matrix ``[n_rows, n_features]``
 * \param n_rows       Number of prediction rows
 * \param raw_score    Non-zero to return raw margins instead of probabilities for binary tasks
 * \param num_threads  CPU OpenMP thread count (``<= 0`` for default)
 * \param[out] out_preds Output predictions in model-major layout ``[n_models, n_rows]``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitManyModelPredict(FitManyModelHandle model_handle,
                                             const float* x_row_major,
                                             int32_t n_rows,
                                             int32_t raw_score,
                                             int32_t num_threads,
                                             double* out_preds);

/*!
 * \brief Serialize a retained FitManyModelHandle into a caller-provided binary buffer ("FLFM" v1 format).
 *        Pass ``buffer_len == 0`` (with ``out_buffer == NULL``) to query the required byte length in ``*out_len``.
 *
 * \param model_handle   Retained model set handle from FLC_FitManyRun, FLC_FitManyRunWeighted, or FLC_FitManyModelLoadFromBuffer
 * \param buffer_len     Capacity of ``out_buffer`` in bytes (``0`` to query required size)
 * \param[out] out_len   Required or written serialized size in bytes
 * \param[out] out_buffer Destination buffer (may be NULL when ``buffer_len == 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitManyModelSaveToBuffer(FitManyModelHandle model_handle,
                                                  int64_t buffer_len,
                                                  int64_t* out_len,
                                                  char* out_buffer);

/*!
 * \brief Deserialize a FitManyModelHandle from a binary buffer created by ``FLC_FitManyModelSaveToBuffer``.
 *        Corrupted or truncated buffers are refused.
 *
 * \param buffer          Serialized binary bytes
 * \param buffer_len      Length of ``buffer`` in bytes
 * \param[out] out_handle Created FitManyModelHandle (free with ``FLC_FitManyModelFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitManyModelLoadFromBuffer(const char* buffer,
                                                    int64_t buffer_len,
                                                    FitManyModelHandle* out_handle);

/*!
 * \brief Query metadata of a retained or deserialized FitManyModelHandle.
 *        Any output pointer may be NULL if that field is not needed.
 *
 * \param model_handle          Retained model set handle
 * \param[out] out_n_models     Optional number of models in the set
 * \param[out] out_n_features   Optional number of input features expected by FLC_FitManyModelPredict
 * \param[out] out_learner_type Optional learner code (0=gbdt, 1=rf, 2=extra_trees)
 * \param[out] out_total_trees  Optional total number of trees across all models
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitManyModelGetInfo(FitManyModelHandle model_handle,
                                             int32_t* out_n_models,
                                             int32_t* out_n_features,
                                             int32_t* out_learner_type,
                                             int32_t* out_total_trees);

/*!
 * \brief Free a FitManyModelHandle created by FLC_FitManyRun with keep_models=1.
 *
 * \param handle Retained model set handle to release
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitManyModelFree(FitManyModelHandle handle);

/*!
 * \brief Fit T independent GBDT / RF / Extra-Trees models with optional per-feature sampling weights (iRF).
 *
 * \param binned_handle          Handle from FLC_FitManyBinnedCreate
 * \param n_models               Number of models ``T`` to train
 * \param y_model_major          Target array in model-major layout ``[T, n_rows]``
 * \param task_types             Optional per-model task codes ``[T]`` (0=regression, 1=binary)
 * \param seeds                  Optional per-model RNG seeds ``[T]``
 * \param feature_mask_indptr    Optional CSR indptr ``[T + 1]`` of per-model allowed features
 * \param feature_mask_indices   Optional CSR indices of allowed features
 * \param exclude_feature        Optional single excluded feature per model ``[T]``
 * \param n_features_out         Output importance width
 * \param perm_seeds             Optional per-model virtual permutation seeds ``[T]``
 * \param row_weights_mode       Row-weight layout: 0=none, 1=shared, 2=per-model
 * \param row_weights            Optional continuous row weights
 * \param n_test                 Number of streaming test rows
 * \param x_test                 Optional row-major float32 test matrix ``[n_test, n_features]``
 * \param feature_weights        Optional non-negative feature sampling weights ``[n_features_out]``
 * \param learner_type           Learner: 0=gbdt, 1=rf, 2=extra_trees
 * \param n_estimators           Maximum trees per model
 * \param max_depth              Maximum depth per tree
 * \param min_child_samples      Minimum samples per leaf
 * \param learning_rate          Shrinkage rate for GBDT
 * \param reg_lambda             L2 regularization weight
 * \param min_split_gain         Minimum gain required to split
 * \param subsample              Row subsample fraction in ``(0, 1]``
 * \param bootstrap              Non-zero to sample rows with replacement
 * \param max_features           Features sampled per split
 * \param early_stopping_window  OOB rolling improvement window
 * \param device_type            Execution device: 0=auto, 1=cpu, 2=cuda, 3=metal
 * \param gpu_device_id          CUDA device ordinal
 * \param num_threads            CPU OpenMP thread count
 * \param keep_models            Non-zero to retain trained ensembles
 * \param max_active_slots       Maximum concurrent GPU model slots
 * \param[out] out_importances_gain     Normalized gain importances ``[T, n_features_out]``
 * \param[out] out_importances_gain_raw Unnormalized gain importances ``[T, n_features_out]``
 * \param[out] out_importances_split    Split-count importances ``[T, n_features_out]``
 * \param[out] out_n_iters              Trees fitted per model ``[T]``
 * \param[out] out_oob_preds            Optional OOB predictions ``[T, n_rows]``
 * \param[out] out_train_preds          Optional training predictions ``[T, n_rows]``
 * \param[out] out_test_preds           Optional test predictions ``[T, n_test]``
 * \param[out] out_peak_gpu_mb          Optional peak GPU memory allocation in MiB
 * \param[out] out_model_handle         Optional retained model handle
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitManyRunWeighted(FitManyBinnedHandle binned_handle,
                                            int32_t n_models,
                                            const float* y_model_major,
                                            const int32_t* task_types,
                                            const uint32_t* seeds,
                                            const int32_t* feature_mask_indptr,
                                            const int32_t* feature_mask_indices,
                                            const int32_t* exclude_feature,
                                            int32_t n_features_out,
                                            const uint32_t* perm_seeds,
                                            int32_t row_weights_mode,
                                            const float* row_weights,
                                            int32_t n_test,
                                            const float* x_test,
                                            const double* feature_weights,
                                            int32_t learner_type,
                                            int32_t n_estimators,
                                            int32_t max_depth,
                                            int32_t min_child_samples,
                                            double learning_rate,
                                            double reg_lambda,
                                            double min_split_gain,
                                            double subsample,
                                            int32_t bootstrap,
                                            double max_features,
                                            int32_t early_stopping_window,
                                            int32_t device_type,
                                            int32_t gpu_device_id,
                                            int32_t num_threads,
                                            int32_t keep_models,
                                            int32_t max_active_slots,
                                            double* out_importances_gain,
                                            double* out_importances_gain_raw,
                                            double* out_importances_split,
                                            int32_t* out_n_iters,
                                            double* out_oob_preds,
                                            double* out_train_preds,
                                            double* out_test_preds,
                                            double* out_peak_gpu_mb,
                                            FitManyModelHandle* out_model_handle);

/*!
 * \brief Export all reachable root-to-leaf decision paths from a retained FitManyModelHandle.
 *        Pass ``out_path_indptr == NULL`` to query ``*out_n_paths`` and ``*out_total_entries``.
 *
 * \param model_handle           Retained model set handle
 * \param[out] out_n_paths       Total number of exported leaf paths
 * \param[out] out_total_entries Total number of feature entries across all paths
 * \param[out] out_path_model_idx  Optional model index per path ``[n_paths]``
 * \param[out] out_path_tree_idx   Optional tree index per path ``[n_paths]``
 * \param[out] out_path_leaf_value Optional leaf prediction per path ``[n_paths]``
 * \param[out] out_path_leaf_weight Optional leaf sample count per path ``[n_paths]``
 * \param[out] out_path_indptr     Optional CSR indptr ``[n_paths + 1]`` (NULL to query sizes)
 * \param[out] out_path_features   Optional CSR feature indices ``[total_entries]``
 * \param[out] out_path_signs      Optional CSR branch signs ``[total_entries]`` (+1 right, -1 left)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_FitManyExportPaths(FitManyModelHandle model_handle,
                                            int32_t* out_n_paths,
                                            int32_t* out_total_entries,
                                            int32_t* out_path_model_idx,
                                            int32_t* out_path_tree_idx,
                                            double* out_path_leaf_value,
                                            int32_t* out_path_leaf_weight,
                                            int32_t* out_path_indptr,
                                            int32_t* out_path_features,
                                            int8_t* out_path_signs);

/*!
 * \brief Run Generalized Random Intersection Trees (gRIT) across B bootstrap replicates of decision paths.
 *
 * \param n_models             Number of bootstrap replicates ``B``
 * \param n_paths              Total number of leaf paths across all replicates
 * \param path_model_idx       Replicate index per path ``[n_paths]``
 * \param path_leaf_weight     Leaf sample weight/count per path ``[n_paths]``
 * \param path_leaf_value      Leaf prediction per path ``[n_paths]``
 * \param path_indptr          CSR indptr ``[n_paths + 1]``
 * \param path_features        CSR feature indices
 * \param path_signs           Optional CSR branch signs (+1 right, -1 left)
 * \param target_threshold     Minimum ``leaf_value`` for target-class paths (NaN uses all paths)
 * \param signed_interactions  Non-zero to distinguish signed items ``2*f + (sign>0)``
 * \param n_rit_trees          Number of RIT trees per bootstrap replicate
 * \param rit_depth            Depth of each RIT tree
 * \param n_child              Branching factor of each RIT node
 * \param min_inter_size       Minimum interaction order to retain
 * \param max_inter_size       Maximum interaction order to retain
 * \param max_interactions     Maximum top interactions to return
 * \param seed                 Deterministic RNG seed
 * \param num_threads          OpenMP thread count (``<= 0`` for default)
 * \param[out] out_n_interactions Number of recovered interactions (``<= max_interactions``)
 * \param[out] out_inter_indptr   Output CSR indptr ``[max_interactions + 1]``
 * \param[out] out_inter_items    Output CSR item indices ``[max_interactions * max_inter_size]``
 * \param[out] out_stability      Output bootstrap stability scores ``[max_interactions]``
 * \param[out] out_prevalence     Output target-class weighted prevalence ``[max_interactions]``
 * \param[out] out_precision      Output weighted leaf precision ``[max_interactions]``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_GeneralizedRIT(int32_t n_models,
                                        int32_t n_paths,
                                        const int32_t* path_model_idx,
                                        const int32_t* path_leaf_weight,
                                        const double* path_leaf_value,
                                        const int32_t* path_indptr,
                                        const int32_t* path_features,
                                        const int8_t* path_signs,
                                        double target_threshold,
                                        int32_t signed_interactions,
                                        int32_t n_rit_trees,
                                        int32_t rit_depth,
                                        int32_t n_child,
                                        int32_t min_inter_size,
                                        int32_t max_inter_size,
                                        int32_t max_interactions,
                                        uint32_t seed,
                                        int32_t num_threads,
                                        int32_t* out_n_interactions,
                                        int32_t* out_inter_indptr,
                                        int32_t* out_inter_items,
                                        double* out_stability,
                                        double* out_prevalence,
                                        double* out_precision);
/*! \brief Handle of a native CPU/CUDA ranger-parity RandomForest model. */
typedef void* RangerForestHandle;

/*!
 * \brief Fit a ranger-parity Random Forest model on CPU or CUDA.
 *
 * \param x                            Row-major float32 feature matrix ``[n_rows, n_features]``
 * \param y                            Target array ``[n_rows]`` (class indices for classification)
 * \param n_rows                       Number of training rows
 * \param n_features                   Number of features
 * \param num_classes                  Number of classes (1 for regression, ``>= 2`` for classification)
 * \param task_type                    Task code: 0=regression, 1=classification, 2=probability
 * \param split_rule                   Split rule code (variance, gini, extratrees, hellinger, maxstat, beta, poisson, geurts)
 * \param num_trees                    Number of trees in the forest
 * \param mtry                         Candidate features sampled per split
 * \param min_node_size                Minimum samples required in a split node
 * \param max_depth                    Maximum tree depth (0 for unlimited)
 * \param max_bin                      Maximum histogram bins per continuous feature
 * \param replace                      Non-zero to sample with replacement
 * \param sample_fraction              Subsample fraction per tree
 * \param num_random_splits            Number of random thresholds per feature for extra-trees
 * \param alpha                        Significance level for maxstat split rule
 * \param minprop                      Lower quantile bound for maxstat split rule
 * \param importance_mode              Importance mode: 0=none, 1=impurity, 2=impurity_corrected, 3=permutation
 * \param scale_permutation_importance Non-zero to scale permutation importance by SD
 * \param local_importance             Non-zero to compute per-sample local permutation importance
 * \param quantreg                     Non-zero to store terminal leaf samples for quantile regression
 * \param keep_inbag                   Non-zero to retain per-tree in-bag sample counts
 * \param holdout                      Non-zero to use case_weights==0 rows as holdout validation
 * \param respect_unordered_factors    Unordered categorical handling mode (0=ignore, 1=order, 2=partition)
 * \param seed                         Deterministic RNG seed
 * \param num_threads                  CPU OpenMP thread count (``<= 0`` for default)
 * \param device_type                  Execution device: 0=auto, 1=cpu, 2=cuda, 3=metal
 * \param gpu_device_id                CUDA device ordinal
 * \param case_weights                 Optional non-negative row weights ``[n_rows]``
 * \param class_weights                Optional class weights ``[num_classes]``
 * \param per_class_sample_frac        Optional per-class sample fractions ``[num_classes]``
 * \param split_select_weights         Optional feature sampling weights (``[n_features]`` or ``[num_trees, n_features]``)
 * \param split_select_weights_per_tree Non-zero if ``split_select_weights`` is per-tree
 * \param always_split_vars            Optional feature indices always considered at every split
 * \param n_always_split               Length of ``always_split_vars``
 * \param is_categorical               Optional binary flags ``[n_features]`` indicating unordered categoricals
 * \param[out] out_handle          Created RangerForestHandle
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RangerForestFit(
    const float* x,
    const float* y,
    int32_t n_rows,
    int32_t n_features,
    int32_t num_classes,
    int32_t task_type,
    int32_t split_rule,
    int32_t num_trees,
    int32_t mtry,
    int32_t min_node_size,
    int32_t max_depth,
    int32_t max_bin,
    int32_t replace,
    double sample_fraction,
    int32_t num_random_splits,
    double alpha,
    double minprop,
    int32_t importance_mode,
    int32_t scale_permutation_importance,
    int32_t local_importance,
    int32_t quantreg,
    int32_t keep_inbag,
    int32_t holdout,
    int32_t respect_unordered_factors,
    uint32_t seed,
    int32_t num_threads,
    int32_t device_type,
    int32_t gpu_device_id,
    const float* case_weights,
    const double* class_weights,
    const double* per_class_sample_frac,
    const double* split_select_weights,
    int32_t split_select_weights_per_tree,
    const int32_t* always_split_vars,
    int32_t n_always_split,
    const uint8_t* is_categorical,
    RangerForestHandle* out_handle);

/*!
 * \brief ``FLC_RangerForestFit`` with scikit-learn's rules, a minimum child size and sample weights.
 *
 * ``split_rule`` 7 grows Extra-Trees as published by Geurts et al. (2006) and implemented by scikit-learn: each of
 * the ``mtry`` candidates gets one threshold, uniform between the feature's smallest and largest value in the node;
 * features are redrawn while all candidates are constant in the node; a split needs no gain; there is no depth cap.
 * ``min_node_size`` is then the smallest node that is split. The CPU and CUDA models are the same.
 *
 * ``sklearn_rules`` applies scikit-learn's rules for splitting a node to the other split rules, which find the best
 * threshold: more features are drawn while all drawn ones are constant in the node; the impurity rules (variance, gini,
 * extratrees, hellinger) need no gain; ``min_node_size`` is the smallest node that is split, in distinct rows; there is
 * no depth cap; a threshold lies halfway to the next bin with rows of the node; a missing value goes to the child with
 * more rows if the node had none in training; a class weight of 0 leaves the rows of the class out; the normalized
 * importances are averaged over the trees.
 *
 * \param x                            Row-major float32 feature matrix ``[n_rows, n_features]``
 * \param y                            Target array ``[n_rows]`` (class indices for classification)
 * \param n_rows                       Number of training rows
 * \param n_features                   Number of features
 * \param num_classes                  Number of classes (1 for regression, ``>= 2`` for classification)
 * \param task_type                    Task code: 0=regression, 1=classification, 2=probability
 * \param split_rule                   Split rule code (variance, gini, extratrees, hellinger, maxstat, beta, poisson, geurts)
 * \param num_trees                    Number of trees in the forest
 * \param mtry                         Candidate features sampled per split
 * \param min_node_size                Minimum samples required in a split node
 * \param min_bucket                   Minimum training rows in each child (geurts or ``sklearn_rules``)
 * \param min_weight_fraction          Minimum share of the tree's total weight in each child, in [0, 0.5] (geurts or ``sklearn_rules``)
 * \param num_draws                    Rows drawn per tree when ``replace`` is set; 0 to use ``sample_fraction`` of the rows with a positive weight (geurts or ``sklearn_rules``)
 * \param sklearn_rules                Non-zero for scikit-learn's rules, 0 for those of ranger, which cap the depth at 32
 * \param max_depth                    Maximum tree depth (0 for unlimited)
 * \param max_bin                      Maximum histogram bins per continuous feature
 * \param replace                      Non-zero to sample with replacement
 * \param sample_fraction              Subsample fraction per tree
 * \param num_random_splits            Number of random thresholds per feature for extra-trees
 * \param alpha                        Significance level for maxstat split rule
 * \param minprop                      Lower quantile bound for maxstat split rule
 * \param importance_mode              Importance mode: 0=none, 1=impurity, 2=impurity_corrected, 3=permutation
 * \param scale_permutation_importance Non-zero to scale permutation importance by SD
 * \param local_importance             Non-zero to compute per-sample local permutation importance
 * \param quantreg                     Non-zero to store terminal leaf samples for quantile regression
 * \param keep_inbag                   Non-zero to retain per-tree in-bag sample counts
 * \param holdout                      Non-zero to use case_weights==0 rows as holdout validation
 * \param respect_unordered_factors    Unordered categorical handling mode (0=ignore, 1=order, 2=partition)
 * \param seed                         Deterministic RNG seed
 * \param num_threads                  CPU OpenMP thread count (``<= 0`` for default)
 * \param device_type                  Execution device: 0=auto, 1=cpu, 2=cuda, 3=metal
 * \param gpu_device_id                CUDA device ordinal
 * \param case_weights                 Optional row probabilities of being drawn into a tree ``[n_rows]``
 * \param sample_weights               Optional weights in the split score and leaf values ``[n_rows]``; 0 leaves a row out (geurts only)
 * \param class_weights                Optional class weights ``[num_classes]``
 * \param per_class_sample_frac        Optional per-class sample fractions ``[num_classes]``; not with ``sklearn_rules``
 * \param split_select_weights         Optional feature sampling weights (``[n_features]`` or ``[num_trees, n_features]``)
 * \param split_select_weights_per_tree Non-zero if ``split_select_weights`` is per-tree
 * \param always_split_vars            Optional feature indices always considered at every split
 * \param n_always_split               Length of ``always_split_vars``
 * \param is_categorical               Optional binary flags ``[n_features]`` indicating unordered categoricals
 * \param[out] out_handle          Created RangerForestHandle
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RangerForestFitEx(
    const float* x,
    const float* y,
    int32_t n_rows,
    int32_t n_features,
    int32_t num_classes,
    int32_t task_type,
    int32_t split_rule,
    int32_t num_trees,
    int32_t mtry,
    int32_t min_node_size,
    int32_t min_bucket,
    double min_weight_fraction,
    int32_t num_draws,
    int32_t sklearn_rules,
    int32_t max_depth,
    int32_t max_bin,
    int32_t replace,
    double sample_fraction,
    int32_t num_random_splits,
    double alpha,
    double minprop,
    int32_t importance_mode,
    int32_t scale_permutation_importance,
    int32_t local_importance,
    int32_t quantreg,
    int32_t keep_inbag,
    int32_t holdout,
    int32_t respect_unordered_factors,
    uint32_t seed,
    int32_t num_threads,
    int32_t device_type,
    int32_t gpu_device_id,
    const float* case_weights,
    const double* sample_weights,
    const double* class_weights,
    const double* per_class_sample_frac,
    const double* split_select_weights,
    int32_t split_select_weights_per_tree,
    const int32_t* always_split_vars,
    int32_t n_always_split,
    const uint8_t* is_categorical,
    RangerForestHandle* out_handle);

/*!
 * \brief Serialize a fitted ranger forest into a caller buffer.
 *
 * \param handle          Fitted forest handle
 * \param buffer_len      Capacity of ``out_buffer`` in bytes (0 to query the size only)
 * \param[out] out_len    Serialized size in bytes
 * \param[out] out_buffer Destination (required when ``buffer_len > 0``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RangerForestSaveToBuffer(
    RangerForestHandle handle,
    int64_t buffer_len,
    int64_t* out_len,
    char* out_buffer);

/*!
 * \brief Load a ranger forest serialized by ``FLC_RangerForestSaveToBuffer``. Corrupted buffers are refused.
 *
 * \param buffer          Serialized bytes
 * \param buffer_len      Length of ``buffer`` in bytes
 * \param[out] out_handle Created RangerForestHandle (free with ``FLC_RangerForestFree``)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RangerForestLoadFromBuffer(
    const char* buffer,
    int64_t buffer_len,
    RangerForestHandle* out_handle);

/*!
 * \brief Release a RangerForestHandle created by FLC_RangerForestFit.
 *
 * \param handle Forest handle to free
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RangerForestFree(RangerForestHandle handle);

/*!
 * \brief Query metadata and OOB error from a fitted RangerForestHandle.
 *
 * \param handle               Fitted forest handle
 * \param[out] out_n_rows      Training row count
 * \param[out] out_n_features  Training feature count
 * \param[out] out_num_classes Class count (1 for regression)
 * \param[out] out_num_trees   Number of fitted trees
 * \param[out] out_used_cuda   Non-zero if trained on CUDA
 * \param[out] out_oob_error   Out-of-bag prediction error
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RangerForestGetMeta(
    RangerForestHandle handle,
    int32_t* out_n_rows,
    int32_t* out_n_features,
    int32_t* out_num_classes,
    int32_t* out_num_trees,
    int32_t* out_used_cuda,
    double* out_oob_error);

/*!
 * \brief Copy OOB predictions, variable importances, local importances, and in-bag counts.
 *
 * \param handle              Fitted forest handle
 * \param[out] out_oob_preds  Optional OOB predictions buffer (may be NULL)
 * \param[out] out_imp_raw    Optional unnormalized variable importances ``[n_features]`` (may be NULL)
 * \param[out] out_imp_norm   Optional normalized variable importances ``[n_features]`` (may be NULL)
 * \param[out] out_local_imp  Optional per-row local importances ``[n_rows, n_features]`` (may be NULL)
 * \param[out] out_inbag      Optional in-bag counts ``[num_trees, n_rows]`` (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RangerForestGetOutputs(
    RangerForestHandle handle,
    double* out_oob_preds,
    double* out_imp_raw,
    double* out_imp_norm,
    double* out_local_imp,
    uint16_t* out_inbag);

/*!
 * \brief Predict with a fitted RangerForestHandle, optionally computing jackknife / infinitesimal jackknife SEs.
 *
 * \param handle         Fitted forest handle
 * \param x              Row-major float32 feature matrix ``[n_test, n_features]``
 * \param n_test         Number of test rows
 * \param se_mode        Standard error mode: 0=none, 1=jackknife, 2=infinitesimal jackknife
 * \param num_threads    CPU OpenMP thread count (``<= 0`` for default)
 * \param[out] out_preds Output predictions buffer
 * \param[out] out_se    Optional standard error buffer (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RangerForestPredict(
    RangerForestHandle handle,
    const float* x,
    int32_t n_test,
    int32_t se_mode,
    int32_t num_threads,
    double* out_preds,
    double* out_se);

/*!
 * \brief Predict terminal node IDs for every sample and tree.
 *
 * \param handle         Fitted forest handle
 * \param x              Row-major float32 feature matrix ``[n_test, n_features]``
 * \param n_test         Number of test rows
 * \param num_threads    CPU OpenMP thread count (``<= 0`` for default)
 * \param[out] out_nodes Output terminal node IDs ``[n_test, num_trees]``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RangerForestPredictTerminalNodes(
    RangerForestHandle handle,
    const float* x,
    int32_t n_test,
    int32_t num_threads,
    int32_t* out_nodes);

/*!
 * \brief Predict conditional quantiles from a quantreg-enabled RangerForestHandle.
 *
 * \param handle             Fitted quantreg forest handle
 * \param x                  Row-major float32 feature matrix ``[n_test, n_features]``
 * \param n_test             Number of test rows
 * \param quantiles          Quantile levels in ``[0, 1]`` of length ``n_quantiles``
 * \param n_quantiles        Number of requested quantiles
 * \param num_threads        CPU OpenMP thread count (``<= 0`` for default)
 * \param[out] out_quantiles Output quantile predictions ``[n_test, n_quantiles]``
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RangerForestPredictQuantiles(
    RangerForestHandle handle,
    const float* x,
    int32_t n_test,
    const double* quantiles,
    int32_t n_quantiles,
    int32_t num_threads,
    double* out_quantiles);

/*!
 * \brief Inspect the node arrays of a single tree in a fitted RangerForestHandle.
 *
 * \param handle                   Fitted forest handle
 * \param tree_idx                 Zero-based tree index
 * \param[out] out_n_nodes         Total number of nodes in the tree
 * \param[out] out_left_child      Optional left child node indices ``[n_nodes]`` (may be NULL)
 * \param[out] out_right_child     Optional right child node indices ``[n_nodes]`` (may be NULL)
 * \param[out] out_split_feature   Optional split feature indices ``[n_nodes]`` (may be NULL)
 * \param[out] out_split_threshold Optional split thresholds ``[n_nodes]`` (may be NULL)
 * \param[out] out_default_left    Optional missing-value default-left flags ``[n_nodes]`` (may be NULL)
 * \param[out] out_is_cat_split    Optional categorical split flags ``[n_nodes]`` (may be NULL)
 * \param[out] out_leaf_count      Optional leaf sample counts ``[n_nodes]`` (may be NULL)
 * \param[out] out_node_values     Optional node/leaf prediction values (may be NULL)
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_RangerForestGetTreeInfo(
    RangerForestHandle handle,
    int32_t tree_idx,
    int32_t* out_n_nodes,
    int32_t* out_left_child,
    int32_t* out_right_child,
    int32_t* out_split_feature,
    double* out_split_threshold,
    uint8_t* out_default_left,
    uint8_t* out_is_cat_split,
    int32_t* out_leaf_count,
    double* out_node_values);
/*!
 * \brief Create a Dataset directly from a packed 1-bit or 2-bit byte buffer (e.g. ``np.packbits``)
 *        without ever expanding values to bytes or floats on the host.
 *
 * \param data             Packed byte buffer
 * \param nrow             Number of samples (rows)
 * \param ncol             Number of features (columns)
 * \param bits_per_value   Bit width per value: ``1`` (8 values/byte) or ``2`` (4 values/byte)
 * \param row_major        ``1`` if each row is packed contiguously; ``0`` if each column is packed contiguously
 * \param bitorder_msb     ``1`` for big-endian bit order (``np.packbits(..., bitorder='big')``); ``0`` for little-endian
 * \param missing_code     For 2-bit inputs, raw code in ``{0,1,2,3}`` representing NaN (e.g. ``3``), or ``-1`` for none
 * \param parameters       Optional Falcata Dataset parameters string (e.g. ``"device_type=cuda"``)
 * \param[out] out         Created DatasetHandle
 * \return 0 on success, -1 on error
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromPackedBits(const uint8_t* data,
                                                     int32_t nrow,
                                                     int32_t ncol,
                                                     int32_t bits_per_value,
                                                     int32_t row_major,
                                                     int32_t bitorder_msb,
                                                     int32_t missing_code,
                                                     const char* parameters,
                                                     DatasetHandle* out);

/*!
 * \brief Create a Dataset directly from a PLINK 1 ``.bed`` file (+ optional ``.bim``/``.fam``)
 *        without expanding 2-bit genotypes to bytes on the host.
 *
 * \param bed_path         Path to ``.bed`` file
 * \param bim_path         Optional path to ``.bim`` file (NULL/"" to infer variant count from ``.bed`` size)
 * \param fam_path         Optional path to ``.fam`` file (NULL/"" if ``n_samples`` is provided)
 * \param n_samples        Sample count (``<= 0`` to infer from ``.fam``)
 * \param n_variants       Variant count (``<= 0`` to infer from ``.bim`` or ``.bed`` file size)
 * \param a1_dosage        ``0`` for ALT/A2 dosage (00->0, 10->1, 11->2, 01->NaN); ``1`` for A1 dosage (00->2, 10->1, 11->0)
 * \param load_fam_label   ``1`` to load ``.fam`` column 6 phenotype as Dataset label when available; ``0`` to skip
 * \param parameters       Optional Falcata Dataset parameters string
 * \param[out] out         Created DatasetHandle
 * \return 0 on success, -1 on error
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromPlinkBed(const char* bed_path,
                                                   const char* bim_path,
                                                   const char* fam_path,
                                                   int32_t n_samples,
                                                   int32_t n_variants,
                                                   int32_t a1_dosage,
                                                   int32_t load_fam_label,
                                                   const char* parameters,
                                                   DatasetHandle* out);

/*!
 * \brief Create a Dataset directly from a PLINK 2 ``.pgen`` file (+ optional ``.pvar``/``.psam``)
 *        without expanding 1-bit/2-bit genotypes to bytes on the host.
 *
 * \param pgen_path        Path to ``.pgen`` file
 * \param pvar_path        Optional path to ``.pvar``/``.bim`` file for variant names/counts
 * \param psam_path        Optional path to ``.psam``/``.fam`` file for sample counts
 * \param n_samples        Sample count (``<= 0`` to read from ``.pgen`` header or ``.psam``)
 * \param n_variants       Variant count (``<= 0`` to read from ``.pgen`` header or ``.pvar``)
 * \param parameters       Optional Falcata Dataset parameters string
 * \param[out] out         Created DatasetHandle
 * \return 0 on success, -1 on error
 */
FALCATA_C_EXPORT int FLC_DatasetCreateFromPlinkPgen(const char* pgen_path,
                                                    const char* pvar_path,
                                                    const char* psam_path,
                                                    int32_t n_samples,
                                                    int32_t n_variants,
                                                    const char* parameters,
                                                    DatasetHandle* out);

/*!
 * \brief Query per-feature bin bit widths (1, 2, 4, 8, 16, 32; 0 if sparse/unused) and total host bin bytes.
 *
 * \param handle              DatasetHandle
 * \param[out] out_bit_widths Buffer of length >= ``num_total_features`` (may be NULL to query bytes only)
 * \param buffer_len          Length of ``out_bit_widths``
 * \param[out] out_num_features Optional output total feature count
 * \param[out] out_host_bytes Optional output total host bin bytes
 * \return 0 on success, -1 on error
 */
FALCATA_C_EXPORT int FLC_DatasetGetFeatureBitWidths(DatasetHandle handle,
                                                    uint8_t* out_bit_widths,
                                                    int32_t buffer_len,
                                                    int32_t* out_num_features,
                                                    uint64_t* out_host_bytes);

/*!
 * \brief Paired group bootstrap for the difference between two sets of predictions of the same rows.
 *
 * Rows that share a group id form one sampling unit. Each replicate draws as many groups as there are, with
 * replacement, and scores both predictions on exactly the same draw. Rows are reduced once to sufficient statistics per
 * group, so memory grows with the number of rows and groups, never with replicates times rows.
 *
 * The draws depend only on ``seed``, the replicate and the number of groups: every device and every number of threads
 * resamples the same groups (see ``FLC_GroupBootstrapDraw``). CPU results are identical for every number of threads.
 * CUDA and Metal add in another order (Metal uses compensated double-double arithmetic with FP64 fallback for
 * numerically ambiguous replicates), so their scores can differ from the CPU's in the last digits.
 *
 * Rows with weight zero contribute nothing, and their label and predictions are never looked at (they may be NaN).
 * A group whose rows all have weight zero is still a sampling unit that can be drawn; remove such rows beforehand to
 * leave the group out. A replicate is degenerate when its drawn groups have no weight, or, for ``pearson``, when the
 * label or a prediction is constant over the drawn rows with positive weight. Degenerate replicates are left out for
 * both predictions, counted in ``out_counts`` and reported by a warning. The call fails if a score is undefined on the
 * data itself.
 *
 * The sums are doubles. Rows that are smaller than others by a factor of about 1e150 (errors for ``rmse``, values for
 * ``pearson``) underflow when squared, and differences between group means below their rounding error are lost.
 *
 * The result describes sampling uncertainty for two fixed predictions under independent groups. It does not account for
 * refitting, or for having picked the predictions after looking at the results.
 *
 * \param label            Label of each row ``[num_rows]``
 * \param pred_a           Predictions A ``[num_rows]``
 * \param pred_b           Predictions B ``[num_rows]``
 * \param weight           Finite nonnegative row weights ``[num_rows]``, or NULL for 1
 * \param group            Group id of each row ``[num_rows]`` in any order, or NULL to resample single rows. At least two
 *                         distinct ids are required
 * \param num_rows         Number of rows
 * \param metric           ``"rmse"`` or ``"pearson"`` (weighted correlation over all rows pooled)
 * \param num_replicates   Number of bootstrap replicates (>= 1)
 * \param confidence_level Coverage of the percentile interval, in (0, 1)
 * \param seed             Random seed
 * \param device_mode      0 = CPU, 1 = CUDA, 2 = Metal, 3 = auto (CUDA if available; on Apple Silicon Metal when
 *                         ``num_groups * num_replicates >= 50,000,000``; else CPU).
 *                         Grouping the rows always runs on the CPU, the replicates run on the device
 * \param gpu_device_id    CUDA device ordinal
 * \param num_threads      CPU threads (<= 0 for the default)
 * \param[out] out_result  ``[6]``: score of A, score of B, difference B - A, its standard error (standard deviation over
 *                         the valid replicates), and the lower and upper end of the percentile interval. The last three
 *                         are NaN with fewer than two valid replicates
 * \param[out] out_counts  ``[6]``: groups, groups without weight, valid replicates, and replicates left out because of
 *                         zero weight, a constant label, a constant prediction (first reason that applies)
 * \param[out] out_replicate_scores Optional ``[2 * num_replicates]``: scores of A and B per replicate, NaN if degenerate
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_PairedGroupBootstrap(const double* label,
                                              const double* pred_a,
                                              const double* pred_b,
                                              const double* weight,
                                              const int64_t* group,
                                              int32_t num_rows,
                                              const char* metric,
                                              int32_t num_replicates,
                                              double confidence_level,
                                              uint64_t seed,
                                              int32_t device_mode,
                                              int32_t gpu_device_id,
                                              int32_t num_threads,
                                              double* out_result,
                                              int64_t* out_counts,
                                              double* out_replicate_scores);

/*!
 * \brief The groups that one replicate of ``FLC_PairedGroupBootstrap`` draws.
 *
 * \param num_groups      Number of distinct group ids
 * \param seed            Random seed
 * \param replicate       Replicate index, from 0
 * \param[out] out_groups ``[num_groups]``: drawn groups, numbered from 0 by ascending group id, with repeats
 * \return 0 when succeed, -1 when failure happens
 */
FALCATA_C_EXPORT int FLC_GroupBootstrapDraw(int32_t num_groups,
                                            uint64_t seed,
                                            int32_t replicate,
                                            int32_t* out_groups);

#endif  /* FALCATA_INCLUDE_FALCATA_C_API_H_ */
