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

/// \file foundBcOffsetCheck.cxx
/// \brief QA of the offsets between the found BC (event selection), the stored BC
///        (reconstruction) and the true BC (MC) of reconstructed collisions.
///
/// Used to choose the BC window around interesting collisions inside which MB MC
/// particles referenced by EMCal cell labels must be kept when filtering
/// gap-triggered AO2Ds. EMCal clusters are attached to a collision when the cells'
/// BC equals the collision's found BC (see emcalCorrectionTask), so the window has
/// to cover the found BC.
///
/// All offsets are differences of global BC numbers (not BC-table row indices).
/// Histograms are filled separately for collisions whose MC collision is
/// interesting (sub-generator != minimumBiasSubGeneratorId) and for MB gap events.
///
/// Requires EvSels in the workflow (event selection), plus McCollisionLabels and
/// McCollisions from the AO2D.

#include "Common/DataModel/EventSelection.h"

#include <Framework/ASoA.h>
#include <Framework/AnalysisDataModel.h>
#include <Framework/AnalysisTask.h>
#include <Framework/Configurable.h>
#include <Framework/HistogramRegistry.h>
#include <Framework/HistogramSpec.h>
#include <Framework/InitContext.h>
#include <Framework/runDataProcessing.h>

#include <TH1.h>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>

using namespace o2;
using namespace o2::framework;

namespace
{
// histogram folders: index 0 = interesting MC collisions, 1 = MB gap MC collisions
static constexpr std::string_view Category[2] = {"interesting/", "minBias/"};

enum Counter {
  kAll = 0,           // reco collisions with an MC label and a valid true BC
  kNoFoundBC,         // event selection found no BC (foundBC index = -1)
  kFoundEqualsTrue,   // found BC == true BC of the own MC collision
  kFoundEqualsStored, // found BC == stored BC
  kFoundOnOtherMc,    // found BC != own true BC, but equals the true BC of another MC collision
  kFoundOnNoMc,       // found BC != own true BC, and no MC collision has its true BC there
  kNCounters
};

static constexpr std::array<const char*, kNCounters> CounterLabels = {
  "all", "no found BC", "found = true", "found = stored", "found on other MC coll.", "found on no MC coll."};
} // namespace

struct FoundBcOffsetCheck {
  Configurable<int> minimumBiasSubGeneratorId{"minimumBiasSubGeneratorId", 0, "sub-generator ID of MB gap events"};
  Configurable<bool> requireSel8{"requireSel8", false, "only use reco collisions passing sel8"};
  ConfigurableAxis axisOffset{"axisOffset", {201, -100.5, 100.5}, "BC offset binning"};
  ConfigurableAxis axisTimeRes{"axisTimeRes", {200, 0., 1000.}, "collision time resolution binning (ns)"};

  HistogramRegistry registry{"registry", {}, OutputObjHandlingPolicy::AnalysisObject};

  using CollisionsWithMc = soa::Join<aod::Collisions, aod::EvSels, aod::McCollisionLabels>;

  void init(InitContext const&)
  {
    const AxisSpec offsetAxis{axisOffset, "#Delta BC"};
    const AxisSpec foundTrueAxis{axisOffset, "found BC #minus true BC"};
    const AxisSpec foundStoredAxis{axisOffset, "found BC #minus stored BC"};
    const AxisSpec storedTrueAxis{axisOffset, "stored BC #minus true BC"};
    const AxisSpec timeResAxis{axisTimeRes, "collision time resolution (ns)"};

    for (const auto& category : Category) {
      const std::string dir(category);

      auto hCounter = registry.add<TH1>((dir + "hCounter").c_str(), "collision counters;;collisions", HistType::kTH1D, {{kNCounters, -0.5, kNCounters - 0.5}});
      for (int i = 0; i < kNCounters; ++i) {
        hCounter->GetXaxis()->SetBinLabel(i + 1, CounterLabels[i]);
      }

      registry.add((dir + "hFoundMinusTrue").c_str(), ";found BC #minus true BC;collisions", HistType::kTH1D, {foundTrueAxis});
      registry.add((dir + "hFoundMinusStored").c_str(), ";found BC #minus stored BC;collisions", HistType::kTH1D, {foundStoredAxis});
      registry.add((dir + "hStoredMinusTrue").c_str(), ";stored BC #minus true BC;collisions", HistType::kTH1D, {storedTrueAxis});
      registry.add((dir + "hStoredMinusTrueNoFoundBC").c_str(), "collisions without found BC;stored BC #minus true BC;collisions", HistType::kTH1D, {storedTrueAxis});

      registry.add((dir + "hFoundMinusTrueVsTimeRes").c_str(), "", HistType::kTH2F, {timeResAxis, foundTrueAxis});
      registry.add((dir + "hFoundMinusStoredVsTimeRes").c_str(), "", HistType::kTH2F, {timeResAxis, foundStoredAxis});
      registry.add((dir + "hFoundMinusTrueVsFoundMinusStored").c_str(), "", HistType::kTH2F, {foundStoredAxis, foundTrueAxis});
    }
  }

  template <int Cat, typename TCollision>
  void fillCollision(TCollision const& collision, int64_t trueBC, std::unordered_map<uint64_t, int> const& nMcCollisionsAtBC)
  {
    registry.fill(HIST(Category[Cat]) + HIST("hCounter"), kAll);

    const auto storedBC = static_cast<int64_t>(collision.template bc_as<aod::BCs>().globalBC());
    registry.fill(HIST(Category[Cat]) + HIST("hStoredMinusTrue"), storedBC - trueBC);

    if (!collision.has_foundBC()) {
      registry.fill(HIST(Category[Cat]) + HIST("hCounter"), kNoFoundBC);
      registry.fill(HIST(Category[Cat]) + HIST("hStoredMinusTrueNoFoundBC"), storedBC - trueBC);
      return;
    }

    const auto foundBC = static_cast<int64_t>(collision.template foundBC_as<aod::BCs>().globalBC());
    const int64_t foundMinusTrue = foundBC - trueBC;
    const int64_t foundMinusStored = foundBC - storedBC;
    const float timeRes = collision.collisionTimeRes();

    if (foundMinusTrue == 0) {
      registry.fill(HIST(Category[Cat]) + HIST("hCounter"), kFoundEqualsTrue);
    } else if (nMcCollisionsAtBC.find(static_cast<uint64_t>(foundBC)) != nMcCollisionsAtBC.end()) {
      registry.fill(HIST(Category[Cat]) + HIST("hCounter"), kFoundOnOtherMc);
    } else {
      registry.fill(HIST(Category[Cat]) + HIST("hCounter"), kFoundOnNoMc);
    }
    if (foundMinusStored == 0) {
      registry.fill(HIST(Category[Cat]) + HIST("hCounter"), kFoundEqualsStored);
    }

    registry.fill(HIST(Category[Cat]) + HIST("hFoundMinusTrue"), foundMinusTrue);
    registry.fill(HIST(Category[Cat]) + HIST("hFoundMinusStored"), foundMinusStored);
    registry.fill(HIST(Category[Cat]) + HIST("hFoundMinusTrueVsTimeRes"), timeRes, foundMinusTrue);
    registry.fill(HIST(Category[Cat]) + HIST("hFoundMinusStoredVsTimeRes"), timeRes, foundMinusStored);
    registry.fill(HIST(Category[Cat]) + HIST("hFoundMinusTrueVsFoundMinusStored"), foundMinusStored, foundMinusTrue);
  }

  void process(CollisionsWithMc const& collisions, aod::McCollisions const& mcCollisions, aod::BCs const&)
  {
    // Number of MC collisions per true global BC in this dataframe. Used to tell whether
    // a found BC that differs from the own true BC sits on another interaction.
    std::unordered_map<uint64_t, int> nMcCollisionsAtBC;
    for (const auto& mcCollision : mcCollisions) {
      if (!mcCollision.has_bc()) {
        continue;
      }
      ++nMcCollisionsAtBC[mcCollision.bc_as<aod::BCs>().globalBC()];
    }

    for (const auto& collision : collisions) {
      if (!collision.has_mcCollision()) {
        continue;
      }
      if (requireSel8.value && !collision.sel8()) {
        continue;
      }
      const auto mcCollision = collision.mcCollision_as<aod::McCollisions>();
      if (!mcCollision.has_bc()) {
        continue;
      }
      const auto trueBC = static_cast<int64_t>(mcCollision.bc_as<aod::BCs>().globalBC());

      if (mcCollision.getSubGeneratorId() == minimumBiasSubGeneratorId.value) {
        fillCollision<1>(collision, trueBC, nMcCollisionsAtBC);
      } else {
        fillCollision<0>(collision, trueBC, nMcCollisionsAtBC);
      }
    }
  }
};

WorkflowSpec defineDataProcessing(ConfigContext const& cfgc)
{
  return WorkflowSpec{adaptAnalysisTask<FoundBcOffsetCheck>(cfgc)};
}
