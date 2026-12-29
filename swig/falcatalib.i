/*!
 * Copyright (c) 2018-2026 Microsoft Corporation. All rights reserved.
 * Copyright (c) 2018-2026 The Falcata developers. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
/* falcatalib.i */
%module falcatalib
%ignore FLC_BoosterSaveModelToString;
%ignore FLC_BoosterRollbackToIteration;
%ignore FLC_BoosterNeedsPrefixRollback;
%ignore FLC_BoosterGetEvalNames;
%ignore FLC_BoosterGetFeatureNames;
%ignore FLC_DatasetCreateFromColumnArrays;
%ignore FLC_BoosterPredictForColumnArrays;
%ignore FLC_BoosterPredictForColumnArraysFastInit;
%ignore FLC_BoosterPredictForColumnArraysFast;
%ignore FLC_ObliqueTransform;
%ignore FLC_ObliqueTransformCUDA;
%ignore FLC_ObliqueTransformMetal;
%ignore FLC_ObliqueTransformRankGauss;
%ignore FLC_ObliqueTransformCUDARankGauss;
%ignore FLC_ObliqueTransformMetalRankGauss;
%ignore FLC_ObliquePoolFit;
%ignore FLC_ObliquePoolFitSupervised;
%ignore FLC_ObliquePoolFitRankGauss;
%ignore FLC_ObliquePoolFitFree;
%ignore FLC_ObliquePoolFitRankGaussFree;
%ignore FLC_ComputeMissingSummary;
%ignore FLC_BoosterSetObliquePool;
%ignore FLC_BoosterSetObliquePoolEx;
%ignore FLC_BoosterSetObliquePoolV2;
%ignore FLC_BoosterClearObliquePool;
%ignore FLC_BoosterHasObliquePool;
%ignore FLC_CatCTRFitTransform;
%ignore FLC_CatCTRTransform;
%ignore FLC_CatCTRTransformEx;
%ignore FLC_FeaturePoolTransformEx;
%ignore FLC_CatCTRFitNestedFold;
%ignore FLC_CatCTRPoolGetInfo;
%ignore FLC_CatCTRPoolFree;
%ignore FLC_BoosterSetCatCTRPool;
%ignore FLC_BoosterHasCatCTRPool;
%ignore FLC_CatCTRPoolToString;
%ignore FLC_CatCTRPoolFromString;
%ignore FLC_EnsembleAggregatePredictions;
%ignore FLC_EnsembleAggregatePredictionsEx;
%ignore FLC_EnsembleComputeRFSliceScales;
%ignore FLC_BoosterPredictEnsembleAggCUDA;
%ignore FLC_BoosterPredictEnsembleAggCUDAEx;
%ignore FLC_BoosterPredictEnsembleAggMetal;
%ignore FLC_BoostersPredictForMat;
%ignore FLC_BoostersPredictForMatMetal;
%ignore FLC_ResolveDeviceType;
%ignore FLC_EnsembleResolveSpecDevice;
%ignore FLC_EnsembleAutoMaxBinEx;
%ignore FLC_EnsembleDiverseFamiliesAdaptiveEx2;
%ignore FLC_EnsembleSparsePrunedFamiliesEx;
%ignore FLC_EnsembleNoInteractionFamiliesEx;
%ignore FLC_ComposeRowMult;
%ignore FLC_RecalibratePrior;
%ignore FLC_BoosterChoosePredictDevice;
%ignore FLC_EvaluateAutoCudaCost;
%ignore FLC_GetAutoCudaCostDefaults;
%ignore FLC_BoosterPredictForMatAuto;
%ignore FLC_BoosterPredictForMatAutoEx;
%ignore FLC_BuildFoldIds;
%ignore FLC_BuildFoldIdsFromDataset;
%ignore FLC_EnsembleAutoNRepeats;
%ignore FLC_EnsembleDiverseFamiliesAdaptiveEx;
%ignore FLC_EnsembleRepeatedFoldIds;
%ignore FLC_EnsembleSparseFeatureMask;
%ignore FLC_EnsembleSparsePrunedFamilies;
%ignore FLC_EnsembleNoInteractionFamilies;
%ignore FLC_EnsembleSparseObliqueFamilies;
%ignore FLC_EnsembleNeuralConfigs;
%ignore FLC_BuildTimeSeriesSplits;
%ignore FLC_BoosterGetTreesToDataFrameVectorSizes;
%ignore FLC_BoosterTreesToDataFrameVector;
%ignore FLC_EnsembleClassifyOverride;
%ignore FLC_EnsembleClassifyOverrides;
%ignore FLC_EnsembleTrainCPU;
%ignore FLC_EnsembleTrainCUDAEx;
%ignore FLC_EnsembleTrainCUDAEx2;
%ignore FLC_EnsembleTrainCUDAEx3;
%ignore FLC_EnsembleTrainCPUEx;
%ignore FLC_EnsembleTrainCPUEx2;
%ignore FLC_EnsembleTrainCPUEx3;
%ignore FLC_EnsembleTrainMetal;
%ignore FLC_EnsembleTrainMetalEx3;
%ignore FLC_EnsembleTrainFoldMembersEx2;
%ignore FLC_EnsembleMergeBoostersWithIntercept;
%ignore FLC_EnsembleMergeBoostersWithClassInterceptsEx2;
%ignore FLC_EnsembleSelectPearson;
%ignore FLC_EnsembleSelectPearsonCUDA;
%ignore FLC_EnsembleSelectAndMergeCUDA;
%ignore FLC_FitNonNegativeRidge;
%ignore FLC_FitNonNegativeRidgeCUDA;
%ignore FLC_FitNonNegativeLogistic;
%ignore FLC_FitNonNegativeLogisticCUDA;
%ignore FLC_FitCaruanaGreedy;
%ignore FLC_FitCaruanaGreedyCUDA;
%ignore FLC_SelectEnsembleWeightsCVCUDA;
%ignore FLC_IsolationForestSaveToFile;
%ignore FLC_IsolationForestFitEx;
%ignore FLC_IsolationForestSaveToBuffer;
%ignore FLC_IsolationForestLoadFromFile;
%ignore FLC_IsolationForestLoadFromBuffer;
%ignore FLC_IsolationForestGetMetadata;
%ignore FLC_FitManyBinnedCreate;
%ignore FLC_FitManyBinnedFree;
%ignore FLC_FitManyRun;
%ignore FLC_FitManyRunWeighted;
%ignore FLC_FitManyModelPredict;
%ignore FLC_FitManyModelSaveToBuffer;
%ignore FLC_FitManyModelLoadFromBuffer;
%ignore FLC_FitManyModelGetInfo;
%ignore FLC_FitManyModelFree;
%ignore FLC_FitManyExportPaths;
%ignore FLC_GeneralizedRIT;
%ignore FLC_FitMulticlassTemperatureCV;
%ignore FLC_FitMulticlassTemperatureCVCUDA;
%ignore FLC_SelectMulticlassEnsembleWeightsCVCalibrated;
%ignore FLC_SelectMulticlassEnsembleWeightsCVCalibratedEx;
%ignore FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA;
%ignore FLC_RFFKernelFitCV;
%ignore FLC_RFFKernelPredict;
%ignore FLC_RFFKernelFitCVMulticlass;
%ignore FLC_RFFKernelPredictMulticlass;
%ignore FLC_RFFKernelToBytes;
%ignore FLC_RFFKernelFromBytesInfo;
%ignore FLC_RFFKernelFromBytes;
%ignore FLC_BoosterCreateCompositeHybrid;
%ignore FLC_NeuralTabularFitCV;
%ignore FLC_NeuralTabularFitCVEx;
%ignore FLC_NeuralTabularPredict;
%ignore FLC_NeuralTabularPredictEx;
%ignore FLC_NeuralTabularGetInfo;
%ignore FLC_NeuralTabularToBytes;
%ignore FLC_NeuralTabularFromBytes;
%ignore FLC_NeuralTabularFree;
%ignore FLC_EnsembleSelectDiverseTopK;
%ignore FLC_EnsembleFitGroupBalancedBlend;
%ignore FLC_EnsembleFitGroupBalancedBlendCUDA;
%ignore FLC_EnsembleScoreStage1OOF;
%ignore FLC_RankNormalizeCols;
%ignore FLC_EnsembleEvalOOFLoss;
%ignore FLC_EnsembleInterleaveByArchetype;
%ignore FLC_EnsembleBuildL2Matrix;
%ignore FLC_EnsembleSelectTopRawColsByGain;
%ignore FLC_BuildNestedInnerFolds;
%ignore FLC_BuildL2InnerEarlyStopSplit;
%ignore FLC_EnsembleTrainGroup;
%ignore FLC_EnsembleTrainGroupEx;
%ignore FLC_EnsembleTrainGroupEx2;
%ignore FLC_EnsembleTrainSignedMagnitude;
%ignore FLC_EnsembleRunStage1Halving;
%ignore FLC_EnsemblePruneIncompleteFamilies;
%ignore FLC_EnsemblePlanAutoGating;
%ignore FLC_EnsembleClassifySpecs;
%ignore FLC_EnsembleBuildSpecFeatureMasks;
%ignore FLC_FeaturePoolFitTransformV3;
%ignore FLC_FeaturePoolGetInfoV3;
%ignore FLC_FeaturePoolFitTransformV4;
%ignore FLC_FeaturePoolFitTransformEx;
%ignore FLC_FeaturePoolGetInfoV4;
%ignore FLC_EnsembleSparseFeatureMaskEx;
%ignore FLC_ParseDatetimeStrings;
%ignore FLC_ConformalExpDecayWeights;
%ignore FLC_ConformalQuantile;
%ignore FLC_ConformalRegressionCalibrate;
%ignore FLC_ConformalRegressionPredict;
%ignore FLC_ConformalCVPlusPrepare;
%ignore FLC_ConformalCVPlusPredict;
%ignore FLC_ConformalClassifyCalibrate;
%ignore FLC_ConformalClassifyPredict;
%ignore FLC_ConformalRegressionMetrics;
%ignore FLC_ConformalClassificationMetrics;
%ignore FLC_HurdleReconcile;
%ignore FLC_HurdleReconcileEx;
%ignore FLC_BoosterPredictPGBMForMat;
%ignore FLC_BoosterPartialDependence;
%ignore FLC_BoosterCalibratePGBM;
%ignore FLC_BoosterPGBMIntervals;
%ignore FLC_BoosterDistributionalIntervals;
%ignore FLC_BoosterOrdinalExpectedValue;
%ignore FLC_BoosterPredictOrdinalMeanForMatCUDA;
%ignore FLC_BoosterPredictOrdinalMeanForCSRCUDA;
%ignore FLC_BoosterPredictOrdinalMeanForCSCCUDA;
%ignore FLC_BoosterPredictOrdinalMeanForArrowStreamCUDA;
%ignore FLC_BoosterGetOrdinalInfo;
%ignore FLC_BoosterConvertOutput;
%ignore FLC_BoosterApplyOffset;
%ignore FLC_BoosterHasOutputTransform;
%ignore FLC_IBUGCreate;
%ignore FLC_IBUGFree;
%ignore FLC_IBUGPredict;
%ignore FLC_IBUGPredictEx;
%ignore FLC_IBUGCalibrate;
%ignore FLC_IBUGCalibrateEx;
%ignore FLC_EBMFit;
%ignore FLC_EBMFree;
%ignore FLC_EBMPredict;
%ignore FLC_EBMExplainLocal;
%ignore FLC_EBMGetMetadata;
%ignore FLC_EBMGetFeatureBinning;
%ignore FLC_EBMGetTerm;
%ignore FLC_EBMSaveToFile;
%ignore FLC_EBMSaveToBuffer;
%ignore FLC_EBMLoadFromFile;
%ignore FLC_EBMLoadFromBuffer;
%ignore FLC_EBMSetMetadataStrings;
%ignore FLC_EBMGetMetadataStrings;
%ignore FLC_SurvivalForestFit;
%ignore FLC_SurvivalForestFitEx;
%ignore FLC_SurvivalForestFree;
%ignore FLC_SurvivalForestPredictRisk;
%ignore FLC_SurvivalForestPredictCHF;
%ignore FLC_SurvivalForestPredictSurvival;
%ignore FLC_SurvivalForestGetInfo;
%ignore FLC_SurvivalForestGetConfig;
%ignore FLC_SurvivalForestSetFeatureNames;
%ignore FLC_SurvivalForestGetFeatureNames;
%ignore FLC_SurvivalForestSaveToFile;
%ignore FLC_SurvivalForestSaveToBuffer;
%ignore FLC_SurvivalForestLoadFromFile;
%ignore FLC_SurvivalForestLoadFromBuffer;
%ignore FLC_RangerForestFit;
%ignore FLC_RangerForestFitEx;
%ignore FLC_RangerForestSaveToBuffer;
%ignore FLC_RangerForestLoadFromBuffer;
%ignore FLC_RangerForestFree;
%ignore FLC_RangerForestGetMeta;
%ignore FLC_RangerForestGetOutputs;
%ignore FLC_RangerForestPredict;
%ignore FLC_RangerForestPredictTerminalNodes;
%ignore FLC_RangerForestPredictQuantiles;
%ignore FLC_RangerForestGetTreeInfo;
%ignore FLC_SurvivalConcordanceIndex;
%ignore FLC_SurvivalIntegratedBrierScore;
%ignore FLC_SurvivalUnoConcordanceIndex;
%ignore FLC_SurvivalBreslowBaseline;
%ignore FLC_CatSetForestFit;
%ignore FLC_CatSetForestFree;
%ignore FLC_CatSetForestPredict;
%ignore FLC_CatSetForestGetInfo;
%ignore FLC_CatSetForestGetConfig;
%ignore FLC_CatSetForestSaveToFile;
%ignore FLC_CatSetForestSaveToBuffer;
%ignore FLC_CatSetForestLoadFromFile;
%ignore FLC_CatSetForestLoadFromBuffer;
%ignore FLC_CatSetForestSetVocab;
%ignore FLC_CatSetForestGetVocab;
%ignore FLC_BoosterExportTreeliteJsonOwned;
%ignore FLC_BoosterExportOnnxOwned;
%ignore FLC_BoosterExportPmmlOwned;
%ignore FLC_BoosterExportLightGBMOwned;
%ignore FLC_CompileTensorModel;
%ignore FLC_TensorModelFree;
%ignore FLC_TensorModelPredictFloat32;
%ignore FLC_TensorModelSerializeOwned;
%ignore FLC_TensorModelDeserialize;
%ignore FLC_CompileNativeModel;
%ignore FLC_CompiledNativeFree;
%ignore FLC_CompiledNativePredictFloat32;
%ignore FLC_ManyTargetImportance;
%ignore FLC_CrossFitTeacherTrain;
%ignore FLC_CrossFitTeacherTrainEx;
%ignore FLC_DatasetCreateFromPackedBits;
%ignore FLC_DatasetCreateFromPlinkBed;
%ignore FLC_DatasetCreateFromPlinkPgen;
%ignore FLC_DatasetGetFeatureBitWidths;
%ignore FLC_BoosterPredictForCSRCUDA;
%ignore FLC_BoosterPredictForCSCCUDA;
%ignore FLC_BoosterPredictSparseOutputCUDA;
%ignore FLC_BoosterPredictForArrowStreamCUDA;
%ignore FLC_BoosterPredictContribToInputForMatCUDA;
%ignore FLC_BoosterPredictContribToInputForCSRCUDA;
%ignore FLC_BoosterPredictContribToInputForCSCCUDA;
%ignore FLC_BoosterPredictContribToInputForArrowStreamCUDA;
%ignore FLC_PairedGroupBootstrap;
%ignore FLC_GroupBootstrapDraw;
%ignore FLC_NeuralTabularFitCVEx2;
%ignore FLC_NeuralTabularPredictEx2;
%{
/* Includes the header in the wrapper code */
#include "../include/Falcata/export.h"
#include "../include/Falcata/utils/log.h"
#include "../include/Falcata/utils/common.h"
#include "../include/Falcata/c_api.h"
%}

%include "various.i"
%include "carrays.i"
%include "cpointer.i"
%include "stdint.i"

/* Note: instead of using array_functions for string array we apply a typemap instead.
   Future char** parameter names should be added to the typemap.
*/
%apply char **STRING_ARRAY { char **feature_names, char **out_strs }

/* header files */
%include "../include/Falcata/export.h"
%include "../include/Falcata/c_api.h"

%typemap(in, numinputs = 0) JNIEnv *jenv %{
  $1 = jenv;
%}

%newobject FLC_BoosterSaveModelToStringSWIG;
%newobject FLC_BoosterDumpModelSWIG;

%inline %{
  char * FLC_BoosterSaveModelToStringSWIG(BoosterHandle handle,
                                           int start_iteration,
                                           int num_iteration,
                                           int feature_importance_type,
                                           int64_t buffer_len,
                                           int64_t* out_len) {
    char* dst = new char[buffer_len];
    int result = FLC_BoosterSaveModelToString(handle, start_iteration, num_iteration, feature_importance_type, buffer_len, out_len, dst);
    // Reallocate to use larger length
    if (*out_len > buffer_len) {
      delete [] dst;
      int64_t realloc_len = *out_len;
      dst = new char[realloc_len];
      result = FLC_BoosterSaveModelToString(handle, start_iteration, num_iteration, feature_importance_type, realloc_len, out_len, dst);
    }
    if (result != 0) {
      delete [] dst;
      return nullptr;
    }
    return dst;
  }

  char * FLC_BoosterDumpModelSWIG(BoosterHandle handle,
                                   int start_iteration,
                                   int num_iteration,
                                   int feature_importance_type,
                                   int64_t buffer_len,
                                   int64_t* out_len) {
    char* dst = new char[buffer_len];
    int result = FLC_BoosterDumpModel(handle, start_iteration, num_iteration, feature_importance_type, buffer_len, out_len, dst);
    // Reallocate to use larger length
    if (*out_len > buffer_len) {
      delete [] dst;
      int64_t realloc_len = *out_len;
      dst = new char[realloc_len];
      result = FLC_BoosterDumpModel(handle, start_iteration, num_iteration, feature_importance_type, realloc_len, out_len, dst);
    }
    if (result != 0) {
      delete [] dst;
      return nullptr;
    }
    return dst;
  }

  int FLC_BoosterPredictForMatSingle(JNIEnv *jenv,
                                      jdoubleArray data,
                                      BoosterHandle handle,
                                      int data_type,
                                      int ncol,
                                      int is_row_major,
                                      int predict_type,
                                      int start_iteration,
                                      int num_iteration,
                                      const char* parameter,
                                      int64_t* out_len,
                                      double* out_result) {
    double* data0 = (double*)jenv->GetPrimitiveArrayCritical(data, 0);

    int ret = FLC_BoosterPredictForMatSingleRow(handle, data0, data_type, ncol, is_row_major, predict_type, start_iteration,
                                                 num_iteration, parameter, out_len, out_result);

    jenv->ReleasePrimitiveArrayCritical(data, data0, JNI_ABORT);

    return ret;
  }

  /*! \brief Even faster variant of `FLC_BoosterPredictForMatSingle`.
   *
   * Uses `FLC_BoosterPredictForMatSingleRowFast` which is faster
   * than `FLC_BoosterPredictForMatSingleRow` and the trick of
   * `FLC_BoosterPredictForMatSingle` to capture the Java data array
   * using `GetPrimitiveArrayCritical`, which can yield faster access
   * to the array if the JVM passes the actual address to the C++ side
   * instead of performing a copy.
   */
  int FLC_BoosterPredictForMatSingleRowFastCriticalSWIG(JNIEnv *jenv,
                                                         jdoubleArray data,
                                                         FastConfigHandle handle,
                                                         int64_t* out_len,
                                                         double* out_result) {
    double* data0 = (double*)jenv->GetPrimitiveArrayCritical(data, 0);

    int ret = FLC_BoosterPredictForMatSingleRowFast(handle, data0, out_len, out_result);

    jenv->ReleasePrimitiveArrayCritical(data, data0, JNI_ABORT);

    return ret;
  }

  int FLC_BoosterPredictForCSRSingle(JNIEnv *jenv,
                                      jintArray indices,
                                      jdoubleArray values,
                                      int numNonZeros,
                                      BoosterHandle handle,
                                      int indptr_type,
                                      int data_type,
                                      int64_t nelem,
                                      int64_t num_col,
                                      int predict_type,
                                      int start_iteration,
                                      int num_iteration,
                                      const char* parameter,
                                      int64_t* out_len,
                                      double* out_result) {
    // Alternatives
    // - GetIntArrayElements: performs copy
    // - GetDirectBufferAddress: fails on wrapped array
    // Some words of warning for GetPrimitiveArrayCritical
    // https://stackoverflow.com/questions/23258357/whats-the-trade-off-between-using-getprimitivearraycritical-and-getprimitivety

    jboolean isCopy;
    int* indices0 = (int*)jenv->GetPrimitiveArrayCritical(indices, &isCopy);
    double* values0 = (double*)jenv->GetPrimitiveArrayCritical(values, &isCopy);

    int32_t ind[2] = { 0, numNonZeros };

    int ret = FLC_BoosterPredictForCSRSingleRow(handle, ind, indptr_type, indices0, values0, data_type, 2,
                                                 nelem, num_col, predict_type, start_iteration, num_iteration, parameter, out_len, out_result);

    jenv->ReleasePrimitiveArrayCritical(values, values0, JNI_ABORT);
    jenv->ReleasePrimitiveArrayCritical(indices, indices0, JNI_ABORT);

    return ret;
  }

  /*! \brief Even faster variant of `FLC_BoosterPredictForCSRSingle`.
   *
   * Uses `FLC_BoosterPredictForCSRSingleRowFast` which is faster
   * than `FLC_BoosterPredictForMatSingleRow` and the trick of
   * `FLC_BoosterPredictForCSRSingle` to capture the Java data array
   * using `GetPrimitiveArrayCritical`, which can yield faster access
   * to the array if the JVM passes the actual address to the C++ side
   * instead of performing a copy.
   */
  int FLC_BoosterPredictForCSRSingleRowFastCriticalSWIG(JNIEnv *jenv,
                                                         jintArray indices,
                                                         jdoubleArray values,
                                                         int numNonZeros,
                                                         FastConfigHandle handle,
                                                         int indptr_type,
                                                         int64_t nelem,
                                                         int64_t* out_len,
                                                         double* out_result) {
    // Alternatives
    // - GetIntArrayElements: performs copy
    // - GetDirectBufferAddress: fails on wrapped array
    // Some words of warning for GetPrimitiveArrayCritical
    // https://stackoverflow.com/questions/23258357/whats-the-trade-off-between-using-getprimitivearraycritical-and-getprimitivety

    jboolean isCopy;
    int* indices0 = (int*)jenv->GetPrimitiveArrayCritical(indices, &isCopy);
    double* values0 = (double*)jenv->GetPrimitiveArrayCritical(values, &isCopy);

    int32_t ind[2] = { 0, numNonZeros };

    int ret = FLC_BoosterPredictForCSRSingleRowFast(handle, ind, indptr_type, indices0, values0, 2,
                                                     nelem, out_len, out_result);

    jenv->ReleasePrimitiveArrayCritical(values, values0, JNI_ABORT);
    jenv->ReleasePrimitiveArrayCritical(indices, indices0, JNI_ABORT);

    return ret;
  }

  #include <functional>
  #include <vector>

  struct CSRDirect {
          jintArray indices;
          jdoubleArray values;
          int* indices0;
          double* values0;
          int size;
  };

  int FLC_DatasetCreateFromCSRSpark(JNIEnv *jenv,
                                     jobjectArray arrayOfSparseVector,
                                     int num_rows,
                                     int64_t num_col,
                                     const char* parameters,
                                     const DatasetHandle reference,
                                     DatasetHandle* out) {
    jclass sparseVectorClass = jenv->FindClass("org/apache/spark/ml/linalg/SparseVector");
    jmethodID sparseVectorIndices = jenv->GetMethodID(sparseVectorClass, "indices", "()[I");
    jmethodID sparseVectorValues = jenv->GetMethodID(sparseVectorClass, "values", "()[D");

    std::vector<CSRDirect> jniCache;
    jniCache.reserve(num_rows);

    // this needs to be done ahead of time as row_func is invoked from multiple threads
    // these threads would have to be registered with the JVM and also unregistered.
    // It is not clear if that can be achieved with OpenMP
    for (int i = 0; i < num_rows; i++) {
      // get the row
      jobject objSparseVec = jenv->GetObjectArrayElement(arrayOfSparseVector, i);

      // get the size, indices and values
      auto indices = (jintArray)jenv->CallObjectMethod(objSparseVec, sparseVectorIndices);
      if (jenv->ExceptionCheck()) {
        return -1;
      }
      auto values = (jdoubleArray)jenv->CallObjectMethod(objSparseVec, sparseVectorValues);
      if (jenv->ExceptionCheck()) {
        return -1;
      }
      int size = jenv->GetArrayLength(indices);

      // Note: when testing on larger data (e.g. 288k rows per partition and 36mio rows total)
      // using GetPrimitiveArrayCritical resulted in a dead-lock
      // lock arrays
      // int* indices0 = (int*)jenv->GetPrimitiveArrayCritical(indices, 0);
      // double* values0 = (double*)jenv->GetPrimitiveArrayCritical(values, 0);
      // in test-usecase an alternative to GetPrimitiveArrayCritical as it performs copies
      int* indices0 = (int *)jenv->GetIntArrayElements(indices, 0);
      double* values0 = jenv->GetDoubleArrayElements(values, 0);

      jniCache.push_back({indices, values, indices0, values0, size});
    }

    // type is important here as we want a std::function, rather than a lambda
    std::function<void(int idx, std::vector<std::pair<int, double>>& ret)> row_func = [&](int row_num, std::vector<std::pair<int, double>>& ret) {
      auto& jc = jniCache[row_num];
      ret.clear();  // reset size, but not free()
      ret.reserve(jc.size);  // make sure we have enough allocated

      // copy data
      int* indices0p = jc.indices0;
      double* values0p = jc.values0;
      int* indices0e = indices0p + jc.size;

      for (; indices0p != indices0e; ++indices0p, ++values0p)
        ret.emplace_back(*indices0p, *values0p);
    };

    int ret = FLC_DatasetCreateFromCSRFunc(&row_func, num_rows, num_col, parameters, reference, out);

    for (auto& jc : jniCache) {
      // jenv->ReleasePrimitiveArrayCritical(jc.values, jc.values0, JNI_ABORT);
      // jenv->ReleasePrimitiveArrayCritical(jc.indices, jc.indices0, JNI_ABORT);
      jenv->ReleaseDoubleArrayElements(jc.values, jc.values0, JNI_ABORT);
      jenv->ReleaseIntArrayElements(jc.indices, (jint *)jc.indices0, JNI_ABORT);
    }

    return ret;
  }
%}


%include "pointer_manipulation.i"
%include "StringArray_API_extensions.i"
%include "ChunkedArray_API_extensions.i"
