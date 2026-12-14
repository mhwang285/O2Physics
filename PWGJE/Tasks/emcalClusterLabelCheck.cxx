// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file emcalClusterLabelCheck.cxx
/// \brief Consistency check of EMCal cell and cluster MC labels, e.g. after filtering
///        MC particles out of gap-triggered AO2Ds.
///
/// Never dereferences an MC-particle label: every ID is range-checked first, so the
/// task also runs on inputs whose labels are broken.
///
/// processCells (needs only the AO2D plus event selection):
///   every label of every EMCal cell is classified as
///     valid, particle from an interesting MC collision
///     valid, particle from an MB-gap MC collision
///     invalid (-1) with zero fraction   -> AO2D-producer convention, harmless
///     invalid (-1) with NONZERO fraction -> reaches cluster labels; must be 0 after filtering
///     out of range (>= number of MC particles)
///   split by the category of the cell's BC, decided the same way emcalCorrectionTask
///   attaches clusters: through the collisions' found BC.
///
/// processClusters / processAmbiguousClusters (need emcalCorrectionTask in the workflow):
///   label status, leading fraction, fraction sum and leading-particle origin of every
///   cluster, split by the category of the collision the cluster is attached to.
///
/// processClusterOrigin (needs emcalCorrectionTask in the workflow):
///   physics classification of every cluster from its leading valid MC contributor,
///   following the logic of gammaJetTreeProducer (direct / fragmentation / decay
///   photons, merged pi0 / eta, conversions, electrons, hadrons), as a function of
///   cluster energy and split by collision category. Every particle access, including
///   the walk up the mother chain, is range-checked.
///   Reconstructed clusters are identical in filtered and unfiltered files, so any
///   bin-by-bin difference in clusterOrigin/hOrigin is a cluster whose classification
///   changed. Use emccrosstalk.randomizeTCardInducedEnergy = false in
///   emcalCorrectionTask to make the clusters reproducible between runs.
///
/// Run on a filtered and the matching unfiltered AO2D with the same configuration. For
/// cells in BCs of interesting collisions and for clusters in interesting collisions,
/// all histograms should be identical; clusterE should be identical everywhere.

#include "PWGJE/DataModel/EMCALClusters.h"

#include "Common/DataModel/EventSelection.h"

#include <Framework/ASoA.h>
#include <Framework/AnalysisDataModel.h>
#include <Framework/AnalysisTask.h>
#include <Framework/Configurable.h>
#include <Framework/Expressions.h>
#include <Framework/HistogramRegistry.h>
#include <Framework/HistogramSpec.h>
#include <Framework/InitContext.h>
#include <Framework/O2DatabasePDGPlugin.h>
#include <Framework/runDataProcessing.h>

#include <TH1.h>
#include <TH2.h>
#include <TH3.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace o2;
using namespace o2::framework;
using namespace o2::framework::expressions;

namespace
{
// category of a cell's BC, following emcalCorrectionTask (collisions grouped by found BC)
enum BcCategory {
  kBcInteresting = 0, // exactly one collision with this found BC, MC collision interesting -> signal clusters
  kBcNonInteresting,  // exactly one collision, MB or without MC label
  kBcNoCollision,     // no collision -> ambiguous clusters
  kBcMultiCollision,  // two or more collisions -> ambiguous clusters
  kNBcCategories
};
static constexpr std::array<const char*, kNBcCategories> BcCategoryLabels = {
  "1 interesting coll.", "1 non-interesting coll.", "no collision", ">=2 collisions"};

// category of the collision a cluster is attached to
enum CollisionCategory {
  kCollInteresting = 0,
  kCollMinBias,
  kCollNoMc,
  kNCollisionCategories
};
static constexpr std::array<const char*, kNCollisionCategories> CollisionCategoryLabels = {
  "interesting", "MB gap", "no MC label"};

// status of a single label entry
enum LabelStatus {
  kValidInteresting = 0,
  kValidMinBias,
  kInvalidZeroFraction,
  kInvalidWeighted,
  kOutOfRange,
  kNLabelStatus
};
static constexpr std::array<const char*, kNLabelStatus> LabelStatusLabels = {
  "valid, interesting", "valid, MB", "-1, fraction 0", "-1, fraction > 0", "out of range"};

// status of a whole cluster label list
enum ClusterStatus {
  kClusterNoLabels = 0,
  kClusterClean,
  kClusterHasInvalid,
  kClusterLeadingInvalid,
  kClusterOutOfRange,
  kClusterSizeMismatch,
  kNClusterStatus
};
static constexpr std::array<const char*, kNClusterStatus> ClusterStatusLabels = {
  "no labels", "all valid", "has -1", "leading is -1", "out of range", "ids/fractions size mismatch"};

// origin of the leading (largest-fraction) valid contributor
enum LeadingOrigin {
  kLeadingInteresting = 0,
  kLeadingMinBias,
  kNLeadingOrigin
};
static constexpr std::array<const char*, kNLeadingOrigin> LeadingOriginLabels = {
  "interesting MC coll.", "MB MC coll."};

static constexpr int NoMcCollision = -999; // sub-generator ID used for particles without a valid MC collision
static constexpr int EmcalCaloType = 1;

// physics origin of a cluster, from its leading valid contributor (exclusive, in this priority)
enum ClusterOrigin {
  kOriginNoLabels = 0,     // no MC label at all
  kOriginLeadingInvalid,   // largest-fraction entry is -1 or out of range
  kOriginMergedPi0,        // leading and subleading contributors from the same pi0
  kOriginMergedEta,        // leading and subleading contributors from the same eta
  kOriginConvertedPhoton,  // leading contributor is a conversion e+-
  kOriginDirectPhoton,     // prompt photon, top copy from the hard process
  kOriginFragPhoton,       // prompt photon, top copy from showering
  kOriginDecayPhotonPi0,   // decay photon from a pi0
  kOriginDecayPhotonEta,   // decay photon from an eta
  kOriginDecayPhotonOther, // other decay photon
  kOriginElectron,         // primary e+-
  kOriginChargedHadron,    // other charged primary
  kOriginNeutralHadron,    // other neutral primary
  kOriginNoPrimary,        // no physical primary in the leading contributor's mother chain
  kNClusterOrigins
};
static constexpr std::array<const char*, kNClusterOrigins> ClusterOriginLabels = {
  "no labels", "leading invalid", "merged #pi^{0}", "merged #eta", "converted #gamma",
  "direct #gamma", "fragmentation #gamma", "decay #gamma (#pi^{0})", "decay #gamma (#eta)",
  "decay #gamma (other)", "e^{#pm}", "charged hadron", "neutral hadron", "no primary"};

static constexpr int MaxChainDepth = 100;
static constexpr int PromptMaxStatus = 90; // |generator status| below this: prompt (as in gammaJetTreeProducer)
static constexpr int MinFsrStatus = 40;    // top copy status from here on: fragmentation
static constexpr int PdgGamma = 22;
static constexpr int PdgElectron = 11;
static constexpr int PdgPi0 = 111;
static constexpr int PdgEta = 221;
} // namespace

struct EmcalClusterLabelCheck {
  Configurable<int> minimumBiasSubGeneratorId{"minimumBiasSubGeneratorId", 0, "sub-generator ID of MB gap events"};
  Configurable<int> clusterDefinition{"clusterDefinition", 10, "storage ID of the cluster definition to check (kV3Default = 10), -1 for all"};
  Configurable<float> minClusterEnergy{"minClusterEnergy", 0.f, "minimum cluster energy (GeV)"};

  HistogramRegistry registry{"registry", {}, OutputObjHandlingPolicy::AnalysisObject};

  using CollisionsMc = soa::Join<aod::Collisions, aod::EvSels, aod::McCollisionLabels>;
  using EmcalMcCells = soa::Filtered<soa::Join<aod::Calos, aod::McCaloLabels_001>>;
  using MatchedMcClusters = soa::Join<aod::EMCALClusters, aod::EMCALMCClusters>;
  using AmbiguousMcClusters = soa::Join<aod::EMCALAmbiguousClusters, aod::EMCALAmbiguousMCClusters>;

  Filter emcalCellFilter = aod::calo::caloType == EmcalCaloType;

  Service<o2::framework::O2DatabasePDG> pdg;

  template <typename THist, typename TLabels>
  static void setBinLabels(THist* axis, TLabels const& labels)
  {
    for (std::size_t i = 0; i < labels.size(); ++i) {
      axis->SetBinLabel(i + 1, labels[i]);
    }
  }

  void init(InitContext const&)
  {
    const AxisSpec bcCatAxis{kNBcCategories, -0.5, kNBcCategories - 0.5, "cell BC category"};
    const AxisSpec collCatAxis{kNCollisionCategories, -0.5, kNCollisionCategories - 0.5, "collision category"};
    const AxisSpec labelStatusAxis{kNLabelStatus, -0.5, kNLabelStatus - 0.5, "label status"};
    const AxisSpec clusterStatusAxis{kNClusterStatus, -0.5, kNClusterStatus - 0.5, "cluster status"};
    const AxisSpec leadingOriginAxis{kNLeadingOrigin, -0.5, kNLeadingOrigin - 0.5, "leading contributor"};
    const AxisSpec fractionAxis{110, 0., 1.1, "fraction"};
    const AxisSpec fractionSumAxis{150, 0., 1.5, "sum of fractions"};
    const AxisSpec energyAxis{200, 0., 100., "E (GeV)"};

    if (doprocessCells) {
      auto h = registry.add<TH2>("cells/hLabelStatus", "cell label entries;;", HistType::kTH2D, {bcCatAxis, labelStatusAxis});
      setBinLabels(h->GetXaxis(), BcCategoryLabels);
      setBinLabels(h->GetYaxis(), LabelStatusLabels);
      auto hW = registry.add<TH2>("cells/hWeightedInvalidFraction", "per cell: summed fraction of -1 labels with fraction > 0;;", HistType::kTH2D, {bcCatAxis, fractionSumAxis});
      setBinLabels(hW->GetXaxis(), BcCategoryLabels);
      auto hM = registry.add<TH1>("cells/hSizeMismatch", "cells with ids/fractions size mismatch;;cells", HistType::kTH1D, {bcCatAxis});
      setBinLabels(hM->GetXaxis(), BcCategoryLabels);
      auto hN = registry.add<TH1>("cells/hCells", "EMCal cells;;cells", HistType::kTH1D, {bcCatAxis});
      setBinLabels(hN->GetXaxis(), BcCategoryLabels);
    }

    if (doprocessClusters) {
      auto h = registry.add<TH2>("clusters/hStatus", "clusters;;", HistType::kTH2D, {collCatAxis, clusterStatusAxis});
      setBinLabels(h->GetXaxis(), CollisionCategoryLabels);
      setBinLabels(h->GetYaxis(), ClusterStatusLabels);
      auto hE = registry.add<TH2>("clusters/hEnergy", "cluster energy;;", HistType::kTH2D, {collCatAxis, energyAxis});
      setBinLabels(hE->GetXaxis(), CollisionCategoryLabels);
      auto hL = registry.add<TH2>("clusters/hLeadingFraction", "fraction of leading valid contributor;;", HistType::kTH2D, {collCatAxis, fractionAxis});
      setBinLabels(hL->GetXaxis(), CollisionCategoryLabels);
      auto hS = registry.add<TH2>("clusters/hFractionSum", "sum of fractions of valid contributors;;", HistType::kTH2D, {collCatAxis, fractionSumAxis});
      setBinLabels(hS->GetXaxis(), CollisionCategoryLabels);
      auto hO = registry.add<TH2>("clusters/hLeadingOrigin", "MC collision of leading valid contributor;;", HistType::kTH2D, {collCatAxis, leadingOriginAxis});
      setBinLabels(hO->GetXaxis(), CollisionCategoryLabels);
      setBinLabels(hO->GetYaxis(), LeadingOriginLabels);
      auto hW = registry.add<TH2>("clusters/hInvalidFraction", "summed fraction of -1 entries (clusters with -1 only);;", HistType::kTH2D, {collCatAxis, fractionSumAxis});
      setBinLabels(hW->GetXaxis(), CollisionCategoryLabels);
    }

    if (doprocessClusterOrigin) {
      const AxisSpec originAxis{kNClusterOrigins, -0.5, kNClusterOrigins - 0.5, "cluster origin"};
      auto h = registry.add<TH3>("clusterOrigin/hOrigin", "cluster origin vs energy;;;E (GeV)", HistType::kTH3D, {collCatAxis, originAxis, energyAxis});
      setBinLabels(h->GetXaxis(), CollisionCategoryLabels);
      setBinLabels(h->GetYaxis(), ClusterOriginLabels);
      auto hF = registry.add<TH2>("clusterOrigin/hLeadingFractionInteresting", "clusters in interesting collisions: leading valid fraction per origin;;", HistType::kTH2D, {originAxis, fractionAxis});
      setBinLabels(hF->GetXaxis(), ClusterOriginLabels);
      auto hM = registry.add<TH2>("clusterOrigin/hLeadingFromMinBiasInteresting", "clusters in interesting collisions with an MB-event leading contributor;;", HistType::kTH2D, {originAxis, energyAxis});
      setBinLabels(hM->GetXaxis(), ClusterOriginLabels);
    }

    if (doprocessAmbiguousClusters) {
      auto h = registry.add<TH1>("ambiguous/hStatus", "ambiguous clusters;;clusters", HistType::kTH1D, {clusterStatusAxis});
      setBinLabels(h->GetXaxis(), ClusterStatusLabels);
      registry.add("ambiguous/hLeadingFraction", "fraction of leading valid contributor;fraction;clusters", HistType::kTH1D, {fractionAxis});
      registry.add("ambiguous/hFractionSum", "sum of fractions of valid contributors;sum of fractions;clusters", HistType::kTH1D, {fractionSumAxis});
    }
  }

  // ---------------------------------------------------------------------------
  // helpers
  // ---------------------------------------------------------------------------

  /// sub-generator ID of the MC collision of every MC particle (NoMcCollision if invalid)
  static std::vector<int> buildParticleSubGenerator(aod::McParticles const& mcParticles, aod::McCollisions const& mcCollisions)
  {
    std::vector<int> subGenOfMcCollision;
    subGenOfMcCollision.reserve(mcCollisions.size());
    for (const auto& mcCollision : mcCollisions) {
      subGenOfMcCollision.push_back(mcCollision.getSubGeneratorId());
    }
    std::vector<int> subGenOfParticle(mcParticles.size(), NoMcCollision);
    for (const auto& particle : mcParticles) {
      const auto mcCollisionId = particle.mcCollisionId();
      if (mcCollisionId >= 0 && mcCollisionId < static_cast<int64_t>(subGenOfMcCollision.size())) {
        subGenOfParticle[particle.globalIndex()] = subGenOfMcCollision[mcCollisionId];
      }
    }
    return subGenOfParticle;
  }

  int labelStatus(int64_t id, float fraction, std::vector<int> const& subGenOfParticle) const
  {
    if (id >= static_cast<int64_t>(subGenOfParticle.size())) {
      return kOutOfRange;
    }
    if (id < 0) {
      return fraction > 0.f ? kInvalidWeighted : kInvalidZeroFraction;
    }
    return subGenOfParticle[id] == minimumBiasSubGeneratorId.value ? kValidMinBias : kValidInteresting;
  }

  struct ClusterSummary {
    int status = kClusterNoLabels;
    float leadingValidFraction = -1.f; // largest fraction among valid contributors
    int leadingValidOrigin = -1;       // LeadingOrigin of that contributor
    float validFractionSum = 0.f;
    float invalidFractionSum = 0.f;
  };

  /// summarises a cluster label list; leading = largest fraction (does not rely on ordering)
  template <typename TIds, typename TFractions>
  ClusterSummary summariseCluster(TIds const& ids, TFractions const& fractions, std::vector<int> const& subGenOfParticle) const
  {
    ClusterSummary summary;
    if (ids.size() == 0) {
      return summary;
    }
    if (ids.size() != fractions.size()) {
      summary.status = kClusterSizeMismatch;
      return summary;
    }
    bool hasInvalid = false;
    bool hasOutOfRange = false;
    float leadingAnyFraction = -1.f;
    bool leadingAnyIsInvalid = false;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const int64_t id = ids[i];
      const float fraction = fractions[i];
      const int status = labelStatus(id, fraction, subGenOfParticle);
      if (status == kOutOfRange) {
        hasOutOfRange = true;
        continue;
      }
      const bool invalid = (status == kInvalidWeighted || status == kInvalidZeroFraction);
      if (fraction > leadingAnyFraction) {
        leadingAnyFraction = fraction;
        leadingAnyIsInvalid = invalid;
      }
      if (invalid) {
        hasInvalid = true;
        summary.invalidFractionSum += fraction;
        continue;
      }
      summary.validFractionSum += fraction;
      if (fraction > summary.leadingValidFraction) {
        summary.leadingValidFraction = fraction;
        summary.leadingValidOrigin = (status == kValidMinBias) ? kLeadingMinBias : kLeadingInteresting;
      }
    }
    if (hasOutOfRange) {
      summary.status = kClusterOutOfRange;
    } else if (leadingAnyIsInvalid) {
      summary.status = kClusterLeadingInvalid;
    } else if (hasInvalid) {
      summary.status = kClusterHasInvalid;
    } else {
      summary.status = kClusterClean;
    }
    return summary;
  }

  bool acceptCluster(int definition, float energy) const
  {
    if (clusterDefinition.value >= 0 && definition != clusterDefinition.value) {
      return false;
    }
    return energy >= minClusterEnergy.value;
  }

  // ---------------------------------------------------------------------------
  // process functions (one call per dataframe)
  // ---------------------------------------------------------------------------

  void processCells(CollisionsMc const& collisions, EmcalMcCells const& cells,
                    aod::McParticles const& mcParticles, aod::McCollisions const& mcCollisions)
  {
    const auto subGenOfParticle = buildParticleSubGenerator(mcParticles, mcCollisions);

    // BC row -> {number of collisions with this found BC, whether the (single) collision is interesting}
    struct BcInfo {
      int nCollisions = 0;
      bool interesting = false;
    };
    std::unordered_map<int64_t, BcInfo> bcInfo;
    for (const auto& collision : collisions) {
      if (!collision.has_foundBC()) {
        continue;
      }
      auto& info = bcInfo[collision.foundBCId()];
      ++info.nCollisions;
      info.interesting = collision.has_mcCollision() &&
                         collision.mcCollision_as<aod::McCollisions>().getSubGeneratorId() != minimumBiasSubGeneratorId.value;
    }

    for (const auto& cell : cells) {
      int bcCategory = kBcNoCollision;
      const auto it = bcInfo.find(cell.bcId());
      if (it != bcInfo.end()) {
        if (it->second.nCollisions > 1) {
          bcCategory = kBcMultiCollision;
        } else {
          bcCategory = it->second.interesting ? kBcInteresting : kBcNonInteresting;
        }
      }
      registry.fill(HIST("cells/hCells"), bcCategory);

      const auto ids = cell.mcParticleIds();
      const auto fractions = cell.amplitudeA();
      if (ids.size() != fractions.size()) {
        registry.fill(HIST("cells/hSizeMismatch"), bcCategory);
        continue;
      }
      float weightedInvalidSum = 0.f;
      for (std::size_t i = 0; i < ids.size(); ++i) {
        const int status = labelStatus(ids[i], fractions[i], subGenOfParticle);
        registry.fill(HIST("cells/hLabelStatus"), bcCategory, status);
        if (status == kInvalidWeighted) {
          weightedInvalidSum += fractions[i];
        }
      }
      if (weightedInvalidSum > 0.f) {
        registry.fill(HIST("cells/hWeightedInvalidFraction"), bcCategory, weightedInvalidSum);
      }
    }
  }
  PROCESS_SWITCH(EmcalClusterLabelCheck, processCells, "check EMCal cell MC labels (AO2D + event selection)", true);

  void processClusters(CollisionsMc const& collisions, MatchedMcClusters const& clusters,
                       aod::McParticles const& mcParticles, aod::McCollisions const& mcCollisions)
  {
    const auto subGenOfParticle = buildParticleSubGenerator(mcParticles, mcCollisions);

    std::vector<int> collisionCategory(collisions.size(), kCollNoMc);
    for (const auto& collision : collisions) {
      if (collision.has_mcCollision()) {
        collisionCategory[collision.globalIndex()] =
          collision.mcCollision_as<aod::McCollisions>().getSubGeneratorId() == minimumBiasSubGeneratorId.value ? kCollMinBias : kCollInteresting;
      }
    }

    for (const auto& cluster : clusters) {
      if (!acceptCluster(cluster.definition(), cluster.energy())) {
        continue;
      }
      const auto collisionId = cluster.collisionId();
      const int category = (collisionId >= 0 && collisionId < static_cast<int64_t>(collisionCategory.size()))
                             ? collisionCategory[collisionId]
                             : kCollNoMc;

      const auto summary = summariseCluster(cluster.mcParticleIds(), cluster.amplitudeA(), subGenOfParticle);
      registry.fill(HIST("clusters/hStatus"), category, summary.status);
      registry.fill(HIST("clusters/hEnergy"), category, cluster.energy());
      if (summary.status == kClusterNoLabels || summary.status == kClusterSizeMismatch) {
        continue;
      }
      registry.fill(HIST("clusters/hFractionSum"), category, summary.validFractionSum);
      if (summary.leadingValidOrigin >= 0) {
        registry.fill(HIST("clusters/hLeadingFraction"), category, summary.leadingValidFraction);
        registry.fill(HIST("clusters/hLeadingOrigin"), category, summary.leadingValidOrigin);
      }
      if (summary.status == kClusterHasInvalid || summary.status == kClusterLeadingInvalid) {
        registry.fill(HIST("clusters/hInvalidFraction"), category, summary.invalidFractionSum);
      }
    }
  }
  PROCESS_SWITCH(EmcalClusterLabelCheck, processClusters, "check MC labels of clusters attached to collisions (needs emcalCorrectionTask)", true);

  // ---------------------------------------------------------------------------
  // MC-truth helpers for the origin classification; every index is range-checked
  // ---------------------------------------------------------------------------

  static bool validParticle(int64_t id, aod::McParticles const& mcParticles)
  {
    return id >= 0 && id < static_cast<int64_t>(mcParticles.size());
  }

  /// first mother of a particle, -1 if none or out of range
  static int64_t firstMother(int64_t id, aod::McParticles const& mcParticles)
  {
    const auto mothers = mcParticles.iteratorAt(id).mothersIds();
    if (mothers.size() == 0) {
      return -1;
    }
    const int64_t motherId = mothers[0];
    return validParticle(motherId, mcParticles) ? motherId : -1;
  }

  /// first physical primary in the first-mother chain, starting with the particle itself
  static int64_t findPhysicalPrimary(int64_t id, aod::McParticles const& mcParticles)
  {
    for (int depth = 0; depth < MaxChainDepth && id >= 0; ++depth) {
      if (mcParticles.iteratorAt(id).isPhysicalPrimary()) {
        return id;
      }
      id = firstMother(id, mcParticles);
    }
    return -1;
  }

  /// first particle with the given PDG code in the first-mother chain, starting with the particle itself
  static int64_t findAncestorWithPdg(int64_t id, int pdgCode, aod::McParticles const& mcParticles)
  {
    for (int depth = 0; depth < MaxChainDepth && id >= 0; ++depth) {
      if (mcParticles.iteratorAt(id).pdgCode() == pdgCode) {
        return id;
      }
      id = firstMother(id, mcParticles);
    }
    return -1;
  }

  /// top-most copy of a particle: follow a single mother (or two identical ones) with the same PDG code
  static int64_t topCopy(int64_t id, aod::McParticles const& mcParticles)
  {
    const int pdgCode = mcParticles.iteratorAt(id).pdgCode();
    for (int depth = 0; depth < MaxChainDepth; ++depth) {
      const auto mothers = mcParticles.iteratorAt(id).mothersIds();
      if (mothers.size() == 0 || mothers.size() > 2 || (mothers.size() == 2 && mothers[0] != mothers[1])) {
        break;
      }
      const int64_t motherId = mothers[0];
      if (!validParticle(motherId, mcParticles) || mcParticles.iteratorAt(motherId).pdgCode() != pdgCode) {
        break;
      }
      id = motherId;
    }
    return id;
  }

  /// leading e+- from a photon conversion: not a physical primary, first mother a photon
  /// whose two consecutive daughters are an e+e- pair
  static bool isConversionElectron(int64_t id, aod::McParticles const& mcParticles)
  {
    const auto particle = mcParticles.iteratorAt(id);
    if (std::abs(particle.pdgCode()) != PdgElectron || particle.isPhysicalPrimary()) {
      return false;
    }
    const int64_t motherId = firstMother(id, mcParticles);
    if (motherId < 0 || mcParticles.iteratorAt(motherId).pdgCode() != PdgGamma) {
      return false;
    }
    const auto daughters = mcParticles.iteratorAt(motherId).daughtersIds();
    const int64_t first = daughters[0];
    const int64_t last = daughters[1];
    if (!validParticle(first, mcParticles) || last != first + 1 || !validParticle(last, mcParticles)) {
      return false;
    }
    const int pdg1 = mcParticles.iteratorAt(first).pdgCode();
    const int pdg2 = mcParticles.iteratorAt(last).pdgCode();
    return std::abs(pdg1) == PdgElectron && pdg1 == -pdg2;
  }

  template <typename TIds, typename TFractions>
  int classifyCluster(TIds const& ids, TFractions const& fractions, aod::McParticles const& mcParticles,
                      int64_t& leadingId, float& leadingFraction)
  {
    leadingId = -1;
    leadingFraction = -1.f;
    if (ids.size() == 0 || ids.size() != fractions.size()) {
      return kOriginNoLabels;
    }
    // leading entry overall, and leading / subleading valid entries (largest fractions)
    float anyLeadingFraction = -1.f;
    bool anyLeadingValid = false;
    int64_t subleadingId = -1;
    float subleadingFraction = -1.f;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const int64_t id = ids[i];
      const float fraction = fractions[i];
      const bool valid = validParticle(id, mcParticles);
      if (fraction > anyLeadingFraction) {
        anyLeadingFraction = fraction;
        anyLeadingValid = valid;
      }
      if (!valid) {
        continue;
      }
      if (fraction > leadingFraction) {
        subleadingId = leadingId;
        subleadingFraction = leadingFraction;
        leadingId = id;
        leadingFraction = fraction;
      } else if (fraction > subleadingFraction) {
        subleadingId = id;
        subleadingFraction = fraction;
      }
    }
    if (!anyLeadingValid) {
      return kOriginLeadingInvalid;
    }

    // merged meson: leading and subleading share the same pi0 / eta ancestor
    if (subleadingId >= 0) {
      for (const auto& [mesonPdg, origin] : {std::pair{PdgPi0, kOriginMergedPi0}, std::pair{PdgEta, kOriginMergedEta}}) {
        const int64_t mesonOfLeading = findAncestorWithPdg(leadingId, mesonPdg, mcParticles);
        if (mesonOfLeading >= 0 && mesonOfLeading == findAncestorWithPdg(subleadingId, mesonPdg, mcParticles)) {
          return origin;
        }
      }
    }
    if (isConversionElectron(leadingId, mcParticles)) {
      return kOriginConvertedPhoton;
    }

    const int64_t primaryId = findPhysicalPrimary(leadingId, mcParticles);
    if (primaryId < 0) {
      return kOriginNoPrimary;
    }
    const auto primary = mcParticles.iteratorAt(primaryId);
    const int primaryPdg = primary.pdgCode();
    if (primaryPdg == PdgGamma) {
      if (std::abs(primary.getGenStatusCode()) < PromptMaxStatus) {
        const auto top = mcParticles.iteratorAt(topCopy(primaryId, mcParticles));
        return std::abs(top.getGenStatusCode()) < MinFsrStatus ? kOriginDirectPhoton : kOriginFragPhoton;
      }
      const int64_t motherId = firstMother(primaryId, mcParticles);
      const int motherPdg = motherId >= 0 ? mcParticles.iteratorAt(motherId).pdgCode() : 0;
      if (motherPdg == PdgPi0) {
        return kOriginDecayPhotonPi0;
      }
      if (motherPdg == PdgEta) {
        return kOriginDecayPhotonEta;
      }
      return kOriginDecayPhotonOther;
    }
    if (std::abs(primaryPdg) == PdgElectron) {
      return kOriginElectron;
    }
    const auto* particleInfo = pdg->GetParticle(primaryPdg);
    if (particleInfo && particleInfo->Charge() != 0.) {
      return kOriginChargedHadron;
    }
    return kOriginNeutralHadron;
  }

  void processClusterOrigin(CollisionsMc const& collisions, MatchedMcClusters const& clusters,
                            aod::McParticles const& mcParticles, aod::McCollisions const& mcCollisions)
  {
    const auto subGenOfParticle = buildParticleSubGenerator(mcParticles, mcCollisions);

    std::vector<int> collisionCategory(collisions.size(), kCollNoMc);
    for (const auto& collision : collisions) {
      if (collision.has_mcCollision()) {
        collisionCategory[collision.globalIndex()] =
          collision.mcCollision_as<aod::McCollisions>().getSubGeneratorId() == minimumBiasSubGeneratorId.value ? kCollMinBias : kCollInteresting;
      }
    }

    for (const auto& cluster : clusters) {
      if (!acceptCluster(cluster.definition(), cluster.energy())) {
        continue;
      }
      const auto collisionId = cluster.collisionId();
      const int category = (collisionId >= 0 && collisionId < static_cast<int64_t>(collisionCategory.size()))
                             ? collisionCategory[collisionId]
                             : kCollNoMc;

      int64_t leadingId = -1;
      float leadingFraction = -1.f;
      const int origin = classifyCluster(cluster.mcParticleIds(), cluster.amplitudeA(), mcParticles, leadingId, leadingFraction);
      registry.fill(HIST("clusterOrigin/hOrigin"), category, origin, cluster.energy());

      if (category != kCollInteresting || leadingId < 0) {
        continue;
      }
      registry.fill(HIST("clusterOrigin/hLeadingFractionInteresting"), origin, leadingFraction);
      if (subGenOfParticle[leadingId] == minimumBiasSubGeneratorId.value) {
        registry.fill(HIST("clusterOrigin/hLeadingFromMinBiasInteresting"), origin, cluster.energy());
      }
    }
  }
  PROCESS_SWITCH(EmcalClusterLabelCheck, processClusterOrigin, "classify cluster origin from MC labels (needs emcalCorrectionTask)", true);

  void processAmbiguousClusters(AmbiguousMcClusters const& clusters,
                                aod::McParticles const& mcParticles, aod::McCollisions const& mcCollisions)
  {
    const auto subGenOfParticle = buildParticleSubGenerator(mcParticles, mcCollisions);
    for (const auto& cluster : clusters) {
      if (!acceptCluster(cluster.definition(), cluster.energy())) {
        continue;
      }
      const auto summary = summariseCluster(cluster.mcParticleIds(), cluster.amplitudeA(), subGenOfParticle);
      registry.fill(HIST("ambiguous/hStatus"), summary.status);
      if (summary.status == kClusterNoLabels || summary.status == kClusterSizeMismatch) {
        continue;
      }
      registry.fill(HIST("ambiguous/hFractionSum"), summary.validFractionSum);
      if (summary.leadingValidOrigin >= 0) {
        registry.fill(HIST("ambiguous/hLeadingFraction"), summary.leadingValidFraction);
      }
    }
  }
  PROCESS_SWITCH(EmcalClusterLabelCheck, processAmbiguousClusters, "check MC labels of ambiguous clusters (needs emcalCorrectionTask)", false);
};

WorkflowSpec defineDataProcessing(ConfigContext const& cfgc)
{
  return WorkflowSpec{adaptAnalysisTask<EmcalClusterLabelCheck>(cfgc)};
}
