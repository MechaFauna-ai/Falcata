# C API, R Package & CLI Reference

---

## 1. C API (`include/Falcata/c_api.h`)

Falcata exports a stable C ABI prefixed with **`FLC_*`** in `lib_falcata.so` / `lib_falcata.dylib` / `lib_falcata.dll`.

For existing C/C++ integrations migrating from LightGBM, `include/Falcata/c_api_compat.h` provides zero-cost inline **`LGBM_*`** forwarding aliases to the corresponding `FLC_*` symbols.

Most C API functions return `0` on success and `-1` on failure; call `FLC_GetLastError()` (returns `const char*`) to retrieve the thread-local UTF-8 error message. The four non-`int` exceptions are `FLC_GetLastError` (`const char*`) and `FLC_FreeOwnedBuffer`, `FLC_FreeOwnedDoubleBuffer`, `FLC_SetLastError` (`void`).

### Core & Runtime Utilities

- `FLC_GetLastError`, `FLC_SetLastError`, `FLC_RegisterLogCallback`
- `FLC_DumpParamAliases`
- `FLC_ValidateParameters` — Reject unknown names in a parameter string that sets `strict_params=true`; `FLC_ValidateParameterKeys` — the same for an array of names, when its `strict_flag` argument is non-zero.
- `FLC_SetMaxThreads`, `FLC_GetMaxThreads`
- `FLC_FreeOwnedBuffer`, `FLC_FreeOwnedDoubleBuffer`, `FLC_ByteBufferGetAt`, `FLC_ByteBufferFree`
- `FLC_GetSampleCount`, `FLC_SampleIndices`
- `FLC_BuildFoldIds`, `FLC_BuildFoldIdsFromDataset`, `FLC_BuildTimeSeriesSplits` — Native C++ `KFold`, `StratifiedKFold`, `GroupKFold`, and chronological `TimeSeriesSplit` assignment builders.

### Dataset Construction & Management

- **Host inputs**: `FLC_DatasetCreateFromFile`, `FLC_DatasetCreateFromMat`, `FLC_DatasetCreateFromMats`, `FLC_DatasetCreateFromCSR`, `FLC_DatasetCreateFromCSRFunc`, `FLC_DatasetCreateFromCSC`, `FLC_DatasetCreateFromSampledColumn`, `FLC_DatasetCreateByReference`, `FLC_DatasetCreateByReferenceEx`, `FLC_DatasetCreateFromSerializedReference`, `FLC_DatasetGetSubset`
- **Columnar / Arrow zero-copy**: `FLC_DatasetCreateFromArrowStream`, `FLC_DatasetCreateFromColumnArrays`, `FLC_DatasetSetFieldFromArrowStream`
- **Packed bits & PLINK genotypes**: `FLC_DatasetCreateFromPackedBits`, `FLC_DatasetCreateFromPlinkBed`, `FLC_DatasetCreateFromPlinkPgen` — Read 1-bit and 2-bit values without expanding them to bytes on the host; `FLC_DatasetGetFeatureBitWidths` returns the bits per bin of each feature and the host memory of the bins.
- **Streaming push**: `FLC_DatasetInitStreaming`, `FLC_DatasetPushRows`, `FLC_DatasetPushRowsWithMetadata`, `FLC_DatasetPushRowsByCSR`, `FLC_DatasetPushRowsByCSRWithMetadata`, `FLC_DatasetSetWaitForManualFinish`, `FLC_DatasetMarkFinished`
- **GPU device-resident inputs (Falcata CUDA)**:
  - `FLC_DatasetCreateFromMatDevice`, `FLC_DatasetCreateFromMatsDevice`
  - Chunked GPU builder: `FLC_DatasetDeviceBuilderCreate`, `FLC_DatasetDeviceBuilderSampleChunk`, `FLC_DatasetDeviceBuilderPushChunk`, `FLC_DatasetDeviceBuilderFinish`, `FLC_DatasetDeviceBuilderFree`
  - `FLC_DatasetFreeDeviceData` — Release cached GPU bin buffers owned by a `Dataset`.
- **Metadata & persistence**: `FLC_DatasetSetField`, `FLC_DatasetGetField`, `FLC_DatasetSetFeatureNames`, `FLC_DatasetGetFeatureNames`, `FLC_DatasetGetNumData`, `FLC_DatasetGetNumFeature`, `FLC_DatasetGetFeatureNumBin`, `FLC_DatasetAddFeaturesFrom`, `FLC_DatasetUpdateParamChecking`, `FLC_DatasetSaveBinary`, `FLC_DatasetSerializeReferenceToBinary`, `FLC_DatasetDumpText`, `FLC_DatasetFree`

### Booster Lifecycle & Training

- **Creation & cloning**: `FLC_BoosterCreate`, `FLC_BoosterCreateContinued`, `FLC_BoosterCreateFromModelfile`, `FLC_BoosterLoadModelFromString`, `FLC_BoosterCreateFromBinary`, `FLC_BoosterClone`, `FLC_BoosterFree`
- **Foreign importers (Falcata)**: `FLC_BoosterCreateFromXGBoostJson`, `FLC_BoosterCreateFromXGBoostFile`, `FLC_BoosterCreateFromCatBoostJson`, `FLC_BoosterCreateFromCatBoostFile`
- **Training iterations**: `FLC_BoosterUpdateOneIter`, `FLC_BoosterUpdateOneIterCustom`, `FLC_BoosterUpdateManyIters`, `FLC_BoosterUpdateManyItersWithEval`, `FLC_CVBoostersUpdateManyItersWithEval`, `FLC_BoosterRollbackOneIter`, `FLC_BoosterRollbackToIteration`, `FLC_BoosterNeedsPrefixRollback`, `FLC_BoosterRefit`, `FLC_BoosterRefitMany`, `FLC_BoosterRefitManyForMat`
- **Structure & state**: `FLC_BoosterAddValidData`, `FLC_BoosterResetTrainingData`, `FLC_BoosterResetParameter`, `FLC_BoosterSetRowMult`, `FLC_BoosterSetFeatureViews`, `FLC_BoosterMerge`, `FLC_BoosterShuffleModels`, `FLC_BoosterGetCurrentIteration`, `FLC_BoosterGetOOBStopIterations`, `FLC_BoosterNumModelPerIteration`, `FLC_BoosterNumberOfTotalModel`, `FLC_BoosterGetNumClasses`, `FLC_BoosterGetNumFeature`, `FLC_BoosterGetFeatureNames`, `FLC_BoosterValidateFeatureNames`, `FLC_BoosterGetLinear`, `FLC_BoosterGetLeafValueDim`, `FLC_BoosterGetAverageOutput`, `FLC_BoosterHasOutputTransform`, `FLC_BoosterOutputsClassShares`, `FLC_BoosterGetLoadedParam`, `FLC_BoosterGetEvalCounts`, `FLC_BoosterGetEvalNames`, `FLC_BoosterGetEval`, `FLC_BoosterGetNumPredict`, `FLC_BoosterGetPredict`, `FLC_BoosterGetLeafValue`, `FLC_BoosterSetLeafValue`, `FLC_BoosterFeatureImportance`, `FLC_BoosterFeatureImportancePerOutput`, `FLC_BoosterGetUpperBoundValue`, `FLC_BoosterGetLowerBoundValue`

### Prediction (GPU & CPU)

- **Native CUDA Predictor & Auto Routing (Falcata)**:
  - `FLC_HasCUDAPredictor` — Check whether the loaded library was built with CUDA predictor support.
  - `FLC_BoosterCUDAPredictCostInputs` — Query tree/split statistics for host-side CPU vs GPU routing.
  - `FLC_BoosterChoosePredictDevice`, `FLC_EvaluateAutoCudaCost`, `FLC_GetAutoCudaCostDefaults`, `FLC_BoosterPredictForMatAuto`, `FLC_BoosterPredictForMatAutoEx` — C-ABI cost-model CPU-vs-CUDA/Metal predict device router, direct cost evaluator, and unified auto-dispatched dense predictor (`device_mode`: `0=auto`, `1=cpu`, `2=cuda`, `3=metal`; `...Ex` also writes `out_selected_backend`, per-device executed row counts `out_cpu_rows` / `out_cuda_rows` / `out_metal_rows`, and `out_fallback_reason`).
  - `FLC_BoosterPredictForMatCUDA` — Single-booster GPU prediction (host or device pointers, raw/normal/leaf/TreeSHAP, deterministic or pairwise, native `pred_early_stop`, fused embedded pools, sparse-oblique trees, composite models).
  - `FLC_BoosterPredictForCSRCUDA`, `FLC_BoosterPredictForCSCCUDA`, `FLC_BoosterPredictSparseOutputCUDA`, `FLC_BoosterPredictForArrowStreamCUDA` — Native GPU prediction for CSR/CSC sparse matrices (chunked GPU scatter + O(nnz) ultra-wide binary-search path + sparse TreeSHAP contribution compaction) and Arrow C Stream inputs (direct column-major GPU upload & null-bitmap unpacking).
  - `FLC_BoostersPredictForMatCUDA` — Batched multi-booster GPU prediction powering `falcata.predict_many`.
  - `FLC_BoosterPredictEnsembleAggCUDA`, `FLC_BoosterPredictEnsembleAggCUDAEx` — Fused GPU prediction and aggregation (with optional per-member scaling) for strided multi-member ensemble Boosters.
- **Native Metal Predictor (Apple Silicon)**:
  - `FLC_HasMetalPredictor` — Fast availability probe checking whether the loaded library was built with `USE_METAL=ON` and an Apple Silicon GPU (Apple7+) is available (zero JIT compilation).
  - `FLC_BoosterChoosePredictDeviceMetal` — Choose CPU vs Metal predictor for a host dense matrix using Falcata's native Metal cost model.
  - `FLC_BoosterPredictForMatMetal` — Single-booster Apple Silicon Metal GPU prediction for dense float32/float64 host matrices (raw/normal/leaf/TreeSHAP, native `pred_early_stop`, zero-host-copy Metal expansion for eligible `CatCTRPool`/`FeaturePool` normal/raw predictions without `ObliquePool` or zero-threshold sanitization, and hybrid CPU-expanded `ObliquePool`/composite models including `signed_magnitude`; `deterministic=true` uses exact IEEE-754 double summation in tree order for CPU bit-identity; linear-tree models and unsupported vector-leaf modes fall back to CPU).
  - `FLC_BoosterPredictLeafForMatMetal` — Native `int32` leaf-index Metal GPU prediction without float64 widening.
  - `FLC_BoosterPredictForCSRMetal`, `FLC_BoosterPredictForCSCMetal`, `FLC_BoosterPredictForArrowStreamMetal` — Native Metal GPU prediction for SciPy CSR/CSC sparse matrices and Arrow C Stream columnar batches.
  - `FLC_BoosterPredictForMTLBuffer` — Zero-copy prediction directly on caller-owned `id<MTLBuffer>` input/output buffers with element-aligned, non-overlapping byte offsets (scalar-leaf models without embedded pools).
  - `FLC_BoostersPredictForMatMetal` — Batched multi-booster Apple Silicon Metal prediction powering `falcata.predict_many(..., device="metal")`.
  - `FLC_BoosterPredictEnsembleAggMetal` — Fused Apple Silicon Metal prediction and aggregation (with optional per-member scaling) for strided multi-member ensemble Boosters.
- **CPU Dense / Sparse / Columnar / File**:
  - `FLC_BoostersPredictForMat` — Multi-booster CPU prediction powering `falcata.predict_many(..., device="cpu")`; small jobs run side by side across threads.
  - `FLC_BoosterPredictForMat`, `FLC_BoosterPredictForMats`, `FLC_BoosterPredictForMatSingleRow`, `FLC_BoosterPredictForMatFastInit`, `FLC_BoosterPredictForMatFast`, `FLC_BoosterPredictForMatSingleRowFastInit`, `FLC_BoosterPredictForMatSingleRowFast`
  - `FLC_BoosterPredictForCSR`, `FLC_BoosterPredictForCSRSingleRow`, `FLC_BoosterPredictForCSRFastInit`, `FLC_BoosterPredictForCSRFast`, `FLC_BoosterPredictForCSRSingleRowFastInit`, `FLC_BoosterPredictForCSRSingleRowFast`, `FLC_BoosterPredictForCSC`, `FLC_BoosterPredictSparseOutput`, `FLC_BoosterFreePredictSparse`
  - `FLC_BoosterPredictForArrowStream`, `FLC_BoosterPredictForColumnArrays`, `FLC_BoosterPredictForColumnArraysFastInit`, `FLC_BoosterPredictForColumnArraysFast`
  - `FLC_BoosterPredictForFile`, `FLC_BoosterPredictForFileToArray`, `FLC_BoosterFreePredictForFileResult`, `FLC_BoosterCalcNumPredict`, `FLC_FastConfigFree`, `FLC_BoosterConvertRawScores`
- **Deprecated Arrow functions**: `FLC_DatasetCreateFromArrow`, `FLC_DatasetSetFieldFromArrow`, `FLC_BoosterPredictForArrow` — use the functions of the same name that end in `ArrowStream`
- **Raw scores & offsets**: `FLC_BoosterConvertOutput` (the objective's transform; it does not average the raw scores of a random forest, `FLC_BoosterConvertRawScores` does), `FLC_BoosterApplyOffset` (add an offset once, then convert), `FLC_BoosterNormalizeInitScore` (raw scores of a random forest to an `init_score` for continued training)

- **Feature contributions per input column**: `FLC_BoosterContribToInput` — turns `C_API_PREDICT_CONTRIB` values into contributions of the input columns (embedded pools) on the scale of the averaged margin (random forests); `FLC_BoosterPredictContribToInputForMatCUDA`, `FLC_BoosterPredictContribToInputForCSRCUDA`, `FLC_BoosterPredictContribToInputForCSCCUDA`, and `FLC_BoosterPredictContribToInputForArrowStreamCUDA` compute and fold exact TreeSHAP contributions onto input columns (including optional `column_sources`, RF averaging, and hybrid composite temperature scaling) directly on the GPU per chunk before copying the folded matrix to host or device memory.

- **Partial dependence (CPU, CUDA & Metal)**: `FLC_BoosterPartialDependence` — for 1 to 8 features on a grid of your choice, either from the trees alone (`C_API_PDP_METHOD_RECURSION`, raw scores) or averaged over background rows (`C_API_PDP_METHOD_BRUTE`, raw scores or converted output). For a random forest, the first method returns the average over the trees and the second returns raw scores as their sum

- **Uncertainty, PGBM & Distributional Prediction**:
  - `FLC_BoosterPredictVirtualEnsembleForMat`, `FLC_BoosterPredictVirtualEnsembleForMatEx`, `FLC_BoosterVirtualEnsembleOutputWidth` — Single-pass virtual-ensemble mean & uncertainty scoring (CPU, CUDA & hybrid Metal traversal).
  - `FLC_BoosterPredictPGBMForMat`, `FLC_BoosterPredictPGBMForMatEx`, `FLC_BoosterCalibratePGBM`, `FLC_BoosterCalibratePGBMEx`, `FLC_BoosterPGBMIntervals` — PGBM leaf variance propagation (CPU, CUDA & hybrid Metal traversal), NLL `tree_correlation` calibration, and two-sided Normal prediction intervals.
  - `FLC_BoosterDistributionalIntervals` — Analytical prediction intervals for `distributional` boosters.
  - `FLC_BoosterOrdinalExpectedValue`, `FLC_BoosterPredictOrdinalMeanForMatCUDA`, `FLC_BoosterPredictOrdinalMeanForCSRCUDA`, `FLC_BoosterPredictOrdinalMeanForCSCCUDA`, `FLC_BoosterPredictOrdinalMeanForArrowStreamCUDA`, `FLC_BoosterGetOrdinalInfo` — Expected value (including fused GPU-reduced dense/CSR/CSC/Arrow prediction), thresholds and interval widths of `ordinal_cdf` boosters.

### Model Serialization, Native Export & Inspection

- **Text & FALB Binary**: `FLC_BoosterSaveModel`, `FLC_BoosterSaveModelToString`, `FLC_BoosterSaveModelToStringOwned`, `FLC_BoosterSaveModelToBinary`, `FLC_BoosterSaveModelToBinaryOwned`
- **Zero-dependency native exporters (ONNX, Treelite, PMML & FPGA RTL)**: `FLC_BoosterExportOnnxOwned`, `FLC_BoosterExportTreeliteJsonOwned`, `FLC_BoosterExportPmmlOwned`, `FLC_BoosterExportFpga`, `falcata_export_fpga` (the same without calibration data or a report buffer)
- **Stock LightGBM model text**: `FLC_BoosterExportLightGBMOwned` — fails for every model LightGBM would predict differently
- **Model inspection**: `FLC_BoosterDumpModel`, `FLC_BoosterDumpModelOwned`, `FLC_BoosterDumpSingleTreeOwned`, `FLC_BoosterGetTreesToDataFrameSizes`, `FLC_BoosterTreesToDataFrame`, `FLC_BoosterGetTreesToDataFrameVectorSizes`, `FLC_BoosterTreesToDataFrameVector`, `FLC_BoosterGetSplitThresholdsOwned`, `FLC_BoosterInspectStructure`, `FLC_BoosterExtractTreeSubset`

*(Note: `*Owned` functions allocate exact-sized buffers inside `lib_falcata` so callers avoid double-pass size queries; free them with `FLC_FreeOwnedBuffer` or `FLC_FreeOwnedDoubleBuffer`.)*

### Batched Ensembles, AutoML Selection & Imbalanced Learning

- **Batched training**: `FLC_EnsembleTrainCUDA`, `FLC_EnsembleTrainCUDAEx`, `FLC_EnsembleTrainCUDAEx2`, `FLC_EnsembleTrainCUDAEx3`, `FLC_EnsembleTrainCPU`, `FLC_EnsembleTrainCPUEx`, `FLC_EnsembleTrainCPUEx2`, `FLC_EnsembleTrainCPUEx3`, `FLC_EnsembleTrainMetal`, `FLC_EnsembleTrainMetalEx3`, `FLC_EnsembleTrainFoldMembers`, `FLC_EnsembleTrainFoldMembersEx`, `FLC_EnsembleTrainFoldMembersEx2`, `FLC_EnsembleTrainGroup`, `FLC_EnsembleTrainGroupEx`, `FLC_EnsembleTrainGroupEx2`, `FLC_BuildSignedMagnitudeTargets`, `FLC_EnsembleTrainSignedMagnitude`, `FLC_EnsembleRunStage1Halving`, `FLC_EnsemblePruneIncompleteFamilies`, `FLC_EnsembleClassifyOverride`, `FLC_EnsembleClassifyOverrides`
- **Family catalogs, adaptive defaults & successive halving**: `FLC_ResolveDeviceType`, `FLC_EnsembleResolveSpecDevice`, `FLC_EnsembleDiverseFamilies`, `FLC_EnsembleDiverseFamiliesEx`, `FLC_EnsembleDiverseFamiliesAdaptive`, `FLC_EnsembleDiverseFamiliesAdaptiveEx`, `FLC_EnsembleDiverseFamiliesAdaptiveEx2`, `FLC_EnsembleImbalancedFamilies`, `FLC_EnsembleLinearFamilies`, `FLC_EnsembleNoInteractionFamilies`, `FLC_EnsembleNoInteractionFamiliesEx`, `FLC_EnsembleSparseObliqueFamilies`, `FLC_EnsembleNeuralConfigs`, `FLC_EnsembleSparseFeatureMask`, `FLC_EnsembleSparseFeatureMaskEx`, `FLC_EnsembleSparsePrunedFamilies`, `FLC_EnsembleSparsePrunedFamiliesEx`, `FLC_EnsembleAutoMaxBin`, `FLC_EnsembleAutoMaxBinEx`, `FLC_EnsembleAutoNFold`, `FLC_EnsembleAutoNRepeats`, `FLC_EnsembleRepeatedFoldIds`, `FLC_EnsembleScoreStage1OOF`, `FLC_EnsembleEvalOOFLoss`, `FLC_RankNormalizeCols`, `FLC_EnsembleInterleaveByArchetype`, `FLC_EnsembleSelectDiverseTopK`, `FLC_EnsemblePlanAutoGating`, `FLC_EnsembleClassifySpecs`, `FLC_EnsembleBuildSpecFeatureMasks`, `FLC_RegressionTargetProfile`, `FLC_EnsembleSkewedRegressionFamilies`, `FLC_ComputeDuanSmearing`, `FLC_EnsembleTransformTarget`, `FLC_EnsembleCalibrateTransformedOOF`
- **Merging, composite models & aggregation**: `FLC_EnsembleMergeBoosters`, `FLC_EnsembleMergeBoostersWithIntercept`, `FLC_EnsembleMergeBoostersWithClassIntercepts`, `FLC_EnsembleMergeBoostersWithClassInterceptsEx`, `FLC_EnsembleMergeBoostersWithClassInterceptsEx2`, `FLC_EnsembleSelectAndMerge`, `FLC_EnsembleSelectAndMergeEx`, `FLC_EnsembleSelectAndMergeEx2`, `FLC_EnsembleSelectAndMergeCUDA`, `FLC_EnsembleSelectPearson`, `FLC_EnsembleSelectPearsonCUDA`, `FLC_EnsembleFitGroupBalancedBlend`, `FLC_EnsembleFitGroupBalancedBlendCUDA`, `FLC_BoosterCreateCompositeAdditive`, `FLC_BoosterCreateCompositeL2Stack`, `FLC_BoosterCreateCompositeHybrid`, `FLC_BoosterCreateSignedMagnitude`, `FLC_BoosterAddSignedMagnitudeTerms`, `FLC_BoosterIsComposite`, `FLC_EnsembleBuildL2Matrix`, `FLC_EnsembleSelectTopRawColsByGain`, `FLC_BuildNestedInnerFolds`, `FLC_BuildL2InnerEarlyStopSplit`, `FLC_EnsembleAggregatePredictions`, `FLC_EnsembleAggregatePredictionsEx`, `FLC_EnsembleComputeRFSliceScales`
- **Soft labels in `[0, 1]`**: train with `objective=cross_entropy` and `valid_metric_kind=11`; pass `soft_labels=1` to `FLC_EnsembleSelectAndMergeEx`, and `metric_kind=5` to `FLC_EnsembleScoreStage1OOF`, `FLC_EnsembleEvalOOFLoss` and `FLC_EnsembleRunStage1Halving` (`stage1_metric_kind`)
- **Convex, greedy, multiclass, kernel & neural learners**: `FLC_FitNonNegativeRidge`, `FLC_FitNonNegativeRidgeCUDA`, `FLC_FitNonNegativeLogistic`, `FLC_FitNonNegativeLogisticCUDA`, `FLC_FitCaruanaGreedy`, `FLC_FitCaruanaGreedyCUDA`, `FLC_SelectEnsembleWeightsCV`, `FLC_SelectEnsembleWeightsCVCUDA`, `FLC_SelectMulticlassEnsembleWeightsCV`, `FLC_FitMulticlassTemperatureCV`, `FLC_FitMulticlassTemperatureCVCUDA`, `FLC_SelectMulticlassEnsembleWeightsCVCalibrated`, `FLC_SelectMulticlassEnsembleWeightsCVCalibratedEx`, `FLC_SelectMulticlassEnsembleWeightsCVCalibratedExCUDA`, `FLC_OptimizeBinaryThreshold`, `FLC_RFFKernelFitCV`, `FLC_RFFKernelFitCVMulticlass`, `FLC_RFFKernelPredict`, `FLC_RFFKernelPredictMulticlass`, `FLC_RFFKernelToBytes`, `FLC_RFFKernelFromBytesInfo`, `FLC_RFFKernelFromBytes`, `FLC_NeuralTabularFitCV`, `FLC_NeuralTabularFitCVEx`, `FLC_NeuralTabularFitCVEx2`, `FLC_NeuralTabularPredict`, `FLC_NeuralTabularPredictEx`, `FLC_NeuralTabularPredictEx2`, `FLC_NeuralTabularGetInfo`, `FLC_NeuralTabularToBytes`, `FLC_NeuralTabularFromBytes`, `FLC_NeuralTabularFree`
- **Cross-fitted teacher**: `FLC_CrossFitTeacherTrain`, `FLC_CrossFitTeacherTrainEx` — regression students on X from labels mixed with a nested cross-fitted teacher that also sees training-only features, and in the `Ex` variant from extra unlabeled examples that the teacher labels.
- **Imbalanced learning & `row_mult`**: `FLC_EnsembleImbalanceProfile`, `FLC_BuildRowMult`, `FLC_ComposeRowMult`, `FLC_FindTomekLinks`, `FLC_FindTomekLinksCV`, `FLC_RecalibratePrior`

### Embedded Feature Pools (`ObliquePool`, `CatCTRPool` & `FeaturePool`)

- **Oblique projections, RankGauss & missingness summaries**: `FLC_ObliquePoolFit`, `FLC_ObliquePoolFitSupervised`, `FLC_ObliquePoolFitFree`, `FLC_ObliquePoolFitRankGauss`, `FLC_ObliquePoolFitRankGaussFree`, `FLC_ObliqueTransform`, `FLC_ObliqueTransformRankGauss`, `FLC_ObliqueTransformCUDA`, `FLC_ObliqueTransformCUDARankGauss`, `FLC_ObliqueTransformMetal`, `FLC_ObliqueTransformMetalRankGauss`, `FLC_ObliqueShouldUseMetal`, `FLC_ComputeMissingSummary`, `FLC_BoosterSetObliquePool`, `FLC_BoosterSetObliquePoolEx`, `FLC_BoosterSetObliquePoolV2`, `FLC_BoosterClearObliquePool`, `FLC_BoosterHasObliquePool`
- **CatBoost-style CTR pools (binary, regression, multiclass, nested & v3 RSFC; CPU/CUDA fit, CPU/CUDA/Metal standalone transform via `Ex`)**: `FLC_CatCTRFitTransform`, `FLC_CatCTRFitTransformMulticlass`, `FLC_CatCTRFitTransformV3`, `FLC_CatCTRFitTransformEx`, `FLC_CatCTRFitNestedFold`, `FLC_CatCTRFitOrderedPerms`, `FLC_CatCTRFitOrderedPermsEx`, `FLC_CatCTRTransform`, `FLC_CatCTRTransformEx`, `FLC_CatCTRPoolGetInfo`, `FLC_CatCTRPoolGetNumTargets`, `FLC_CatCTRPoolGetNumRSFCSpecs`, `FLC_CatCTRPoolFree`, `FLC_CatCTRPoolToString`, `FLC_CatCTRPoolFromString`, `FLC_BoosterSetCatCTRPool`, `FLC_BoosterHasCatCTRPool`
- **Native Feature Engineering Pool (`FeaturePool` v2/v3/v4 & datetime parsing; CPU/CUDA fit, CPU/CUDA/Metal standalone transform via `Ex`)**: `FLC_FeaturePoolFitTransform`, `FLC_FeaturePoolFitTransformV3`, `FLC_FeaturePoolFitTransformV4`, `FLC_FeaturePoolFitTransformEx`, `FLC_ParseDatetimeStrings`, `FLC_FeaturePoolTransform`, `FLC_FeaturePoolTransformEx`, `FLC_FeaturePoolGetInfo`, `FLC_FeaturePoolGetInfoV3`, `FLC_FeaturePoolGetInfoV4`, `FLC_FeaturePoolFree`, `FLC_FeaturePoolToString`, `FLC_FeaturePoolFromString`, `FLC_BoosterSetFeaturePool`, `FLC_BoosterHasFeaturePool`

### Isolation Forest

- **Native CPU/CUDA/Metal Isolation Forest**: `FLC_IsolationForestFit`, `FLC_IsolationForestFitEx` (feature subsampling and bootstrap), `FLC_IsolationForestScore`, `FLC_IsolationForestComputeOffset`, `FLC_IsolationForestSaveToFile`, `FLC_IsolationForestSaveToBuffer`, `FLC_IsolationForestLoadFromFile`, `FLC_IsolationForestLoadFromBuffer`, `FLC_IsolationForestGetMetadata`, `FLC_IsolationForestFree`

### Specialized Native Models & Conformal Uncertainty

- **Causal & Uplift Forests**: `FLC_CausalForestFit`, `FLC_CausalForestPredict`, `FLC_CausalForestPredictInterval`, `FLC_CausalForestEstimateATE`, `FLC_UpliftMetrics`, `FLC_CausalForestGetInfo`, `FLC_CausalForestSaveToFile`, `FLC_CausalForestSaveToBuffer`, `FLC_CausalForestLoadFromFile`, `FLC_CausalForestLoadFromBuffer`, `FLC_CausalForestFree`
- **Conformal Prediction**: `FLC_ConformalExpDecayWeights`, `FLC_ConformalQuantile`, `FLC_ConformalRegressionCalibrate`, `FLC_ConformalRegressionPredict`, `FLC_ConformalCVPlusPrepare`, `FLC_ConformalCVPlusPredict`, `FLC_ConformalClassifyCalibrate`, `FLC_ConformalClassifyPredict`, `FLC_ConformalRegressionMetrics`, `FLC_ConformalClassificationMetrics`
- **Signed hurdle reconciliation**: `FLC_HurdleReconcile` (CPU & CUDA, device pointers supported on CUDA), `FLC_HurdleReconcileEx` (CPU, CUDA & Metal via `device_mode=2`)
- **Comparison of predictions (CPU, CUDA & Metal)**: `FLC_PairedGroupBootstrap`, `FLC_GroupBootstrapDraw`
- **IBUG (Instance-Based Tree Uncertainty; CPU, CUDA & Metal)**: `FLC_IBUGCreate`, `FLC_IBUGFree`, `FLC_IBUGPredict`, `FLC_IBUGPredictEx`, `FLC_IBUGCalibrate`, `FLC_IBUGCalibrateEx`
- **Explainable Boosting Machines (EBM / GA2M)**: `FLC_EBMFit`, `FLC_EBMFree`, `FLC_EBMPredict`, `FLC_EBMExplainLocal`, `FLC_EBMGetMetadata`, `FLC_EBMGetFeatureBinning`, `FLC_EBMGetTerm`, `FLC_EBMSaveToFile`, `FLC_EBMSaveToBuffer`, `FLC_EBMLoadFromFile`, `FLC_EBMLoadFromBuffer`, `FLC_EBMSetMetadataStrings`, `FLC_EBMGetMetadataStrings`
- **Random Survival Forests**: `FLC_SurvivalForestFit`, `FLC_SurvivalForestFitEx` (maxstat options and feature blocks), `FLC_SurvivalForestFree`, `FLC_SurvivalForestPredictRisk`, `FLC_SurvivalForestPredictCHF`, `FLC_SurvivalForestPredictSurvival`, `FLC_SurvivalForestGetInfo`, `FLC_SurvivalForestGetConfig`, `FLC_SurvivalForestSetFeatureNames`, `FLC_SurvivalForestGetFeatureNames`, `FLC_SurvivalForestSaveToFile`, `FLC_SurvivalForestSaveToBuffer`, `FLC_SurvivalForestLoadFromFile`, `FLC_SurvivalForestLoadFromBuffer`, `FLC_SurvivalConcordanceIndex`, `FLC_SurvivalUnoConcordanceIndex` (corrects for censoring with the training data), `FLC_SurvivalIntegratedBrierScore`, `FLC_SurvivalBreslowBaseline` (cumulative baseline hazard from the log-risk of a Cox model)
- **Categorical-Set Decision Forests (`CatSetForest`)**: `FLC_CatSetForestFit`, `FLC_CatSetForestFree`, `FLC_CatSetForestPredict`, `FLC_CatSetForestGetInfo`, `FLC_CatSetForestGetConfig`, `FLC_CatSetForestSaveToFile`, `FLC_CatSetForestSaveToBuffer`, `FLC_CatSetForestLoadFromFile`, `FLC_CatSetForestLoadFromBuffer`, `FLC_CatSetForestSetVocab`, `FLC_CatSetForestGetVocab`
- **Batched Multi-Model Training (`fit_many` & iRF)**: `FLC_FitManyBinnedCreate`, `FLC_FitManyBinnedFree`, `FLC_FitManyRun`, `FLC_FitManyRunWeighted`, `FLC_FitManyModelPredict`, `FLC_FitManyModelSaveToBuffer`, `FLC_FitManyModelLoadFromBuffer`, `FLC_FitManyModelGetInfo`, `FLC_FitManyModelFree`, `FLC_FitManyExportPaths`, `FLC_GeneralizedRIT`
- **Feature importance for many targets (CPU, CUDA & Metal)**: `FLC_ManyTargetImportance` — fits small forests or boosted models for each target on shared features (one per target, or `num_repeats`) and returns the importance of each feature for each target
- **Ranger-style Random Forests (`falcata.ranger`)**: `FLC_RangerForestFit`, `FLC_RangerForestFitEx` (scikit-learn's rules, minimum child size and sample weights), `FLC_RangerForestFree`, `FLC_RangerForestPredict`, `FLC_RangerForestPredictQuantiles`, `FLC_RangerForestPredictTerminalNodes`, `FLC_RangerForestGetMeta`, `FLC_RangerForestGetOutputs`, `FLC_RangerForestGetTreeInfo`, `FLC_RangerForestSaveToBuffer`, `FLC_RangerForestLoadFromBuffer`

### Lossless Forest Compression & Native Compilers

- **Unified Auto-Compressor**: `FLC_CompressAuto`, `FLC_AutoFree`, `FLC_AutoPredictFloat32`, `FLC_AutoPredictFloat64`, `FLC_AutoGetPlanJsonOwned`, `FLC_AutoGetBooster`, `FLC_AutoSerializeOwned`, `FLC_AutoDeserialize`
- **Lossless entropy coding (`FENC`)**: `FLC_CompressLosslessEncodingOwned`, `FLC_DecompressLosslessEncoding`
- **QuickScorer / v-QuickScorer / RapidScorer**: `FLC_CompressQuickScorer`, `FLC_QuickScorerFree`, `FLC_QuickScorerPredictFloat32`, `FLC_QuickScorerPredictFloat64`
- **Algebraic Decision Diagrams (`FADD`) & Born-Again trees**: `FLC_CompressAdd`, `FLC_AddFree`, `FLC_AddPredictFloat32`, `FLC_AddPredictFloat64`, `FLC_AddSerializeOwned`, `FLC_AddDeserialize`, `FLC_CompressBornAgain`
- **Native codegen & GPU FIL**: `FLC_CompilerEmitCSourceOwned`, `FLC_CompilerEmitLlvmIrOwned`, `FLC_CompilerRunLlvmRangeParallel`, `FLC_CompilerExtractHummingbirdOwned`, `FLC_CompileTensorModel`, `FLC_TensorModelFree`, `FLC_TensorModelPredictFloat32`, `FLC_TensorModelSerializeOwned`, `FLC_TensorModelDeserialize`, `FLC_CompileNativeModel`, `FLC_CompiledNativeFree`, `FLC_CompiledNativePredictFloat32`, `FLC_CompileFilGpu`, `FLC_FilGpuFree`, `FLC_FilGpuPredictFloat32`, `FLC_FilGpuBenchmarkDeviceMs`

### Distributed Network

- `FLC_NetworkInit`, `FLC_NetworkInitWithFunctions`, `FLC_NetworkFree`

---

## 2. R Package (`falcata`)

Falcata ships an R package under `R-package/` requiring R ≥ 4.0 and C++17 (`data.table`, `Matrix`, `R6`, `jsonlite`).

### Building & Installing the R Package

From a checkout of the repository:

```bash
sh build-cran-package.sh
R CMD INSTALL falcata_*.tar.gz
```

### Exported R API

The R package keeps LightGBM-compatible function names (`lgb.*`) alongside `falcata` entry points:

- **Training & CV**: `falcata()`, `lgb.train()`, `lgb.cv()`
- **Random Forests & Bioinformatics Drop-Ins**: `falcata.ranger()` (with S3 `predict.falcata.ranger`), `falcata.treeInfo()`, `falcata.xgbtrain()`, `falcata.use_in_scDblFinder()`
- **Datasets**: `lgb.Dataset()`, `lgb.Dataset.construct()`, `lgb.Dataset.create.valid()`, `lgb.Dataset.save()`, `lgb.Dataset.set.categorical()`, `lgb.Dataset.set.reference()`, `lgb.slice.Dataset()`, `lgb.convert_with_rules()`, `get_field()`, `set_field()`
- **Persistence & Prediction**: `predict()` (S3 method on `lgb.Booster`), `lgb.save()`, `lgb.load()`, `lgb.dump()`, `lgb.make_serializable()`, `lgb.restore_handle()`, `lgb.drop_serialized()`, `lgb.configure_fast_predict()`
- **Inspection & Plotting**: `lgb.importance()`, `lgb.plot.importance()`, `lgb.interpret()`, `lgb.plot.interpretation()`, `lgb.model.dt.tree()`, `lgb.get.eval.result()`
- **Threading**: `setFalcataThreads()` / `getFalcataThreads()` (aliases `setLGBMthreads()` / `getLGBMthreads()`)

---

## 3. Command-Line Tools

### A. Python Artifact CLI (`python -m falcata`)

Convert saved models losslessly (or with optional size-reduction flags) between LightGBM text and Falcata binary (`.falb`):

```bash
python -m falcata convert INPUT OUTPUT [options]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--format {auto,txt,falb}` | `auto` | Output format (`auto` detects `.falb` vs text by file extension). |
| `--drop-stats` | off | Discard per-node counts/weights (~3× smaller FALB; disables `pred_contrib`). |
| `--drop-diagnostics` | off | Discard `split_gain`/`internal_value` (disables gain importance). |
| `--f32-leaves` | off | Store leaf values as `float32` (**lossy**, ~35% smaller). |
| `--compress-level N` | `6` | FALB zlib level `0..9` (`0` keeps sections uncompressed and mmap-able). |

### B. Native C++ CLI (`falcata`)

When built with `-DBUILD_CLI=ON` (the default for CMake builds), the `falcata` executable runs config-file-driven tasks directly from the shell:

```bash
# Train using a config file (and optional inline parameter overrides)
./falcata config=train.conf device_type=cuda quant_mode=fixedpoint

# Predict
./falcata config=predict.conf task=predict input_model=model.txt data=test.csv

# Save a binary .dataset cache for repeated training runs
./falcata config=train.conf task=save_binary
```

All parameters listed in the [Parameters Reference](parameters.md) (including CLI-only `config`, `task`, `data`, `valid_data`, `input_model`, `output_model`, `output_result`, `convert_model`) can be supplied in the config file or as `key=value` command-line arguments.
