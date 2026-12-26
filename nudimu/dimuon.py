"""Opposite-sign dimuon probability, event by event.

The calculation is deliberately *not* a Monte Carlo over decays.  Each
final-state hadron i is an independent source that yields at most ONE
detectable muon: positive with probability a_i, negative with b_i, none
with 1 - a_i - b_i.  Then

    P(no mu+)        = prod_i (1 - a_i)
    P(no mu-)        = prod_i (1 - b_i)
    P(neither)       = prod_i (1 - a_i - b_i)
    P(opposite sign) = 1 - P(no mu+) - P(no mu-) + P(neither)

When every source has a single sign this equals P(mu+) * P(mu-).  The
general form matters for K0L, which can give either sign but never both:
treating its two signs as independent would let one hadron supply both
muons of a pair.  The prompt lepton from
a CC vertex enters with p = 1 if it is a muon above threshold and 0
otherwise, so nu_mu CC events reduce to "probability of finding one mu+",
while NC and nu_e CC events need one of each and are correspondingly rarer.

The muon sign follows the parent's charge for pions and kaons, and the charm
quark for charmed hadrons (D0 gives a positive muon, D0bar a negative one).
Only K0L gives either sign; it gets two candidate rows of weight p/2 that
share one ``source_idx``, so they are combined as exclusive outcomes.

Threshold model
---------------
A muon is "detectable" if its energy at creation exceeds
``e_mu_min``.  Pass a scalar if you want a fixed cut, or use
``transport.muon_threshold_energy(distance_m, medium)`` to convert a
required standoff distance into an energy.  The muon is assumed to be
created at the interaction vertex; a hadron that travels one interaction
length first shifts the effective standoff by ~0.5 m, which is negligible
compared with the tens to hundreds of metres that set the threshold.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .medium import STANDARD_ROCK, Medium
from .species import lookup
from .transport import mean_muon_energy, muon_yield_probability

__all__ = [
    "build_candidates",
    "event_probabilities",
    "probability_vs_energy",
    "MUON_PDG",
]

MUON_PDG = 13
_P_TOL = 1e-6


def _unit(px, py, pz):
    p = np.sqrt(px * px + py * py + pz * pz)
    if p <= 0:
        return 0.0, 0.0, 1.0
    return px / p, py / p, pz / p


def build_candidates(events: pd.DataFrame, e_mu_min: float,
                     medium: Medium = STANDARD_ROCK,
                     include_charm: bool = True) -> pd.DataFrame:
    """Long-format table: one row per (event, potential muon source).

    Parameters
    ----------
    events
        Canonical event table from :mod:`nudimu.events`.
    e_mu_min
        Muon energy at creation required for the muon to count.
    include_charm
        Set False if :func:`nudimu.events.audit_final_states` shows that
        GENIE already decayed the charmed hadrons for you.

    Returns
    -------
    DataFrame with columns
        event_id, e_nu, is_cc, nu_pdg, kind, source_pdg, charge,
        e_parent, p_mu, e_mu_mean, cos_to_lepton, cos_to_beam
    """
    rows = []
    for evt in events.itertuples(index=False):
        lep_dir = _unit(evt.lep_px, evt.lep_py, evt.lep_pz)
        lep_is_muon = abs(int(evt.lep_pdg)) == MUON_PDG

        fs_pdg = np.asarray(evt.fs_pdg)
        fs_e = np.asarray(evt.fs_e, dtype=float)
        fs_px = np.asarray(evt.fs_px, dtype=float)
        fs_py = np.asarray(evt.fs_py, dtype=float)
        fs_pz = np.asarray(evt.fs_pz, dtype=float)

        primary_in_fs = False

        for j in range(len(fs_pdg)):
            pdg = int(fs_pdg[j])
            e = float(fs_e[j])
            d = _unit(fs_px[j], fs_py[j], fs_pz[j])
            cos_lep = float(np.dot(d, lep_dir))
            cos_beam = d[2]

            if abs(pdg) == MUON_PDG:
                # already a muon: prompt, no decay weight
                if lep_is_muon and abs(e - float(evt.lep_e)) < _P_TOL:
                    primary_in_fs = True
                rows.append(
                    dict(
                        event_id=int(evt.event_id), e_nu=float(evt.e_nu),
                        is_cc=bool(evt.is_cc), nu_pdg=int(evt.nu_pdg),
                        kind="prompt", source_pdg=pdg, source_idx=j,
                        charge=-1 if pdg > 0 else +1,   # pdg 13 is mu-
                        e_parent=e, p_mu=float(e >= e_mu_min),
                        e_mu_mean=e, cos_to_lepton=cos_lep, cos_to_beam=cos_beam,
                    )
                )
                continue

            sp = lookup(pdg)
            if sp is None:
                continue
            if sp.lambda_key == "charm" and not include_charm:
                continue

            p = float(muon_yield_probability(sp, e, e_mu_min, medium))
            if p <= 0.0:
                continue
            e_mu = float(mean_muon_energy(sp, e, e_mu_min))

            if sp.muon_sign == 0:
                # K0L: pi- mu+ nu and pi+ mu- nu equally
                charges = ((+1, 0.5), (-1, 0.5))
            else:
                # pi+/K+ -> mu+ (sign of the hadron); charm -> sign of the
                # charm quark, so D0 -> mu+ and D0bar -> mu- despite charge 0
                charges = ((sp.muon_sign, 1.0),)

            for q, frac in charges:
                rows.append(
                    dict(
                        event_id=int(evt.event_id), e_nu=float(evt.e_nu),
                        is_cc=bool(evt.is_cc), nu_pdg=int(evt.nu_pdg),
                        kind="decay", source_pdg=pdg, source_idx=j, charge=q,
                        e_parent=e, p_mu=p * frac, e_mu_mean=e_mu,
                        cos_to_lepton=cos_lep, cos_to_beam=cos_beam,
                    )
                )

        # primary lepton not present in the final-state list (gst sometimes
        # stores it separately): add it explicitly.
        if lep_is_muon and not primary_in_fs:
            pdg = int(evt.lep_pdg)
            rows.append(
                dict(
                    event_id=int(evt.event_id), e_nu=float(evt.e_nu),
                    is_cc=bool(evt.is_cc), nu_pdg=int(evt.nu_pdg),
                    kind="prompt", source_pdg=pdg, source_idx=-1,
                    charge=-1 if pdg > 0 else +1,
                    e_parent=float(evt.lep_e),
                    p_mu=float(float(evt.lep_e) >= e_mu_min),
                    e_mu_mean=float(evt.lep_e),
                    cos_to_lepton=1.0, cos_to_beam=lep_dir[2],
                )
            )

    cols = ["event_id", "e_nu", "is_cc", "nu_pdg", "kind", "source_pdg",
            "source_idx", "charge", "e_parent", "p_mu", "e_mu_mean",
            "cos_to_lepton", "cos_to_beam"]
    return pd.DataFrame(rows, columns=cols)


def event_probabilities(candidates: pd.DataFrame, events: pd.DataFrame,
                        max_opening_angle: Optional[float] = None) -> pd.DataFrame:
    """Per-event P(mu+), P(mu-) and P(opposite-sign pair).

    Parameters
    ----------
    max_opening_angle
        If given (radians), drop candidates whose direction is further than
        this from the primary lepton.  This is how you ask the question
        that actually matters for EarthShine: the A' signal gives two
        tracks a few mrad apart, so a background pair with a 100 mrad
        opening angle is not a background at all.
    """
    cand = candidates
    if max_opening_angle is not None:
        cand = cand[cand["cos_to_lepton"] >= np.cos(max_opening_angle)]

    if len(cand) == 0:
        base = events[["event_id", "e_nu", "is_cc", "nu_pdg"]].copy()
        base["p_plus"] = 0.0
        base["p_minus"] = 0.0
        base["p_os"] = 0.0
        return base

    cand = cand.copy()
    if "source_idx" not in cand:            # old tables: every row is its own source
        cand["source_idx"] = np.arange(len(cand))
    cand["_a"] = np.where(cand["charge"] > 0, cand["p_mu"], 0.0)
    cand["_b"] = np.where(cand["charge"] < 0, cand["p_mu"], 0.0)
    src = cand.groupby(["event_id", "source_idx"])[["_a", "_b"]].sum()

    cap = 1.0 - 1e-15                        # a prompt muon has p = 1
    with np.errstate(divide="ignore"):
        src["_la"] = np.log1p(-np.clip(src["_a"], 0.0, cap))
        src["_lb"] = np.log1p(-np.clip(src["_b"], 0.0, cap))
        src["_lc"] = np.log1p(-np.clip(src["_a"] + src["_b"], 0.0, cap))
    ev = src.groupby(level="event_id")[["_la", "_lb", "_lc"]].sum()

    # 1 - P(no+) - P(no-) + P(neither), written with expm1 to keep precision
    p_plus = -np.expm1(ev["_la"].to_numpy())
    p_minus = -np.expm1(ev["_lb"].to_numpy())
    p_os = np.clip(p_plus + p_minus + np.expm1(ev["_lc"].to_numpy()), 0.0, 1.0)

    out = pd.DataFrame(
        {"event_id": ev.index.to_numpy(),
         "p_plus": p_plus, "p_minus": p_minus, "p_os": p_os}
    )
    base = events[["event_id", "e_nu", "is_cc", "nu_pdg"]].merge(
        out, on="event_id", how="left"
    )
    return base.fillna({"p_plus": 0.0, "p_minus": 0.0, "p_os": 0.0})


def probability_vs_energy(per_event: pd.DataFrame,
                          by: tuple = ("e_nu", "nu_pdg")) -> pd.DataFrame:
    """Mean opposite-sign dimuon probability per interaction, grouped.

    The statistical error quoted is the standard error on the mean of the
    per-event weights, which is the right uncertainty for a weighted
    estimator and will be far smaller than sqrt(N_pairs)/N would suggest
    for a sampled one.
    """
    g = per_event.groupby(list(by))["p_os"]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out = out.rename(columns={"mean": "p_os", "count": "n_events"})
    out["p_os_err"] = out["std"] / np.sqrt(out["n_events"])
    return out.drop(columns=["std"])


def source_breakdown(candidates: pd.DataFrame) -> pd.DataFrame:
    """Which species is carrying the answer, summed over events.

    Sum of p_mu per species, which to leading order in small p is the
    expected number of detectable muons contributed by that species.
    """
    out = (
        candidates.groupby(["kind", "source_pdg"])["p_mu"]
        .agg(["sum", "count"])
        .reset_index()
        .rename(columns={"sum": "expected_muons", "count": "n_candidates"})
        .sort_values("expected_muons", ascending=False)
    )
    total = out["expected_muons"].sum()
    out["fraction"] = out["expected_muons"] / total if total > 0 else np.nan
    return out
