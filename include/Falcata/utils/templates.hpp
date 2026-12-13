/*!
 * Copyright (c) 2026 Falcata contributors. All rights reserved.
 * Licensed under the MIT License. See LICENSE file in the project root for license information.
 */
#ifndef FALCATA_INCLUDE_FALCATA_UTILS_TEMPLATES_HPP_
#define FALCATA_INCLUDE_FALCATA_UTILS_TEMPLATES_HPP_

#include <string>

namespace Falcata {

/*!
 * \brief Return a JSON array string listing available versioned templates.
 *
 * \param kind Filter: ``"all"`` (or nullptr/empty), ``"single"``, or ``"ensemble"``.
 * \return Sorted JSON array of template names.
 */
std::string ListTemplatesJson(const char* kind);

/*!
 * \brief Resolve a versioned single-model hyperparameter template as a JSON object string.
 *
 * \param name              Template identifier (e.g. ``"better_default@v1"``, ``"benchmark_rank1@v1"``).
 * \param task              Learning task: ``"binary"``, ``"regression"``, ``"multiclass"``, or ``"focal"``.
 * \param num_class         Class count (pass <= 0 when unset; required >= 2 for ``"multiclass"``).
 * \param device            Optional ``device_type`` override (nullptr/empty to omit).
 * \param extra_params_json Optional JSON object of extra parameters (keys canonicalized via alias table).
 * \return Canonical JSON object string of Falcata parameters.
 */
std::string GetTemplateParamsJson(const char* name,
                                  const char* task,
                                  int num_class,
                                  const char* device,
                                  const char* extra_params_json = nullptr);

/*!
 * \brief Resolve a versioned heterogeneous ensemble recipe as a JSON object string.
 *
 * \param name                 Ensemble recipe identifier (e.g. ``"diverse_ensemble@v1"``).
 * \param task                 Single-output task: ``"binary"``, ``"regression"``, or ``"focal"``.
 * \param num_class            Optional class count validation (pass <= 0 when unset).
 * \param k                    Number of members in [1, 4096] (pass -1 for recipe default).
 * \param device               ``device_type`` for ensemble base params (nullptr/empty defaults to ``"cuda"``).
 * \param base_seed            Base RNG seed for member bags.
 * \param subsample            Row subsample fraction in (0, 1] (pass NaN for recipe default).
 * \param num_boost_round      Boosting iterations per member (pass -1 for recipe default).
 * \param feature_sampling     ``"per_member"`` (default when nullptr/empty) or ``"shared_per_iter"``.
 * \param pack                 ``"bucketed"`` (default when nullptr/empty) or ``"lockstep"``.
 * \param extra_params_json    Optional JSON object of extra base parameters (keys canonicalized via alias table).
 * \param extra_overrides_json Optional JSON object of extra per-member override arrays (keys canonicalized).
 * \return Canonical JSON object containing ``name``, ``k``, ``base_seed``, ``subsample``,
 *         ``num_boost_round``, ``feature_sampling``, ``pack``, ``params``, and ``overrides``.
 */
std::string GetEnsembleRecipeJson(const char* name,
                                  const char* task,
                                  int num_class,
                                  int k,
                                  const char* device,
                                  int base_seed,
                                  double subsample,
                                  int num_boost_round,
                                  const char* feature_sampling,
                                  const char* pack,
                                  const char* extra_params_json = nullptr,
                                  const char* extra_overrides_json = nullptr);

}  // namespace Falcata

#endif  // FALCATA_INCLUDE_FALCATA_UTILS_TEMPLATES_HPP_
