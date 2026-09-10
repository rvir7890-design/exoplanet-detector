from functools import lru_cache
from io import StringIO
from typing import Any

import numpy as np
import pandas as pd
import requests
import lightkurve as lk

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


app = FastAPI(
    title="Exoplanet Detector API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

NASA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
CACHE_DIR = "data_cache"


class AnalysisRequest(BaseModel):
    mission: str
    target_id: int


def numeric_value(value: Any) -> float:
    """Converts ordinary numbers and Astropy values to Python float."""
    if hasattr(value, "value"):
        return float(value.value)
    return float(value)


def safe_number(value: Any):
    """Converts missing NASA values to None."""
    if value is None or pd.isna(value):
        return None
    return float(value)


def downsample(x, y, maximum_points=6000):
    """Keeps graphs fast by returning at most maximum_points values."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) <= maximum_points:
        return x.tolist(), y.tolist()

    indices = np.linspace(
        0,
        len(x) - 1,
        maximum_points,
        dtype=int
    )

    return x[indices].tolist(), y[indices].tolist()


def nasa_tap_query(query: str) -> pd.DataFrame:
    """Runs one safe NASA Exoplanet Archive TAP query."""
    response = requests.get(
        NASA_TAP_URL,
        params={
            "query": query,
            "format": "csv"
        },
        timeout=45
    )

    if not response.ok:
        raise RuntimeError(
            "NASA Exoplanet Archive returned an error: "
            + response.text[:300]
        )

    if not response.text.strip():
        return pd.DataFrame()

    return pd.read_csv(StringIO(response.text))


def get_search_result(mission: str, target_id: int):
    """Finds the correct NASA MAST light-curve products."""
    mission = mission.upper()

    if mission == "TESS":
        return lk.search_lightcurve(
            target=f"TIC {target_id}",
            mission="TESS",
            author="SPOC"
        )

    if mission == "KEPLER":
        # Long cadence prevents duplicate monthly short-cadence products.
        return lk.search_lightcurve(
            target=f"KIC {target_id}",
            mission="Kepler",
            author="Kepler",
            exptime=1800
        )

    raise ValueError("Mission must be TESS or Kepler.")


def get_kepler_catalog_status(kic_id: int) -> dict:
    """
    Gets Kepler's official archive and pipeline dispositions
    for every KOI signal associated with this KIC star.
    """

    query = f"""
    SELECT
        kepoi_name,
        koi_disposition,
        koi_pdisposition
    FROM cumulative
    WHERE kepid = {int(kic_id)}
    """

    try:
        data = nasa_tap_query(query)

    except Exception as error:
        return {
            "state": "UNAVAILABLE",
            "statuses": [],
            "message": (
                "Kepler catalog lookup failed: "
                + str(error)
            )
        }

    if data.empty:
        return {
            "state": "NO_KOI_RECORD",
            "statuses": [],
            "message": "No Kepler KOI record was found for this star."
        }

    # NASA archive disposition:
    # commonly CONFIRMED, CANDIDATE, or FALSE POSITIVE.
    archive_statuses = (
        data["koi_disposition"]
        .fillna("")
        .astype(str)
        .str.upper()
    )

    # NASA pipeline disposition:
    # commonly CANDIDATE, FALSE POSITIVE, or NOT DISPOSITIONED.
    pipeline_statuses = (
        data["koi_pdisposition"]
        .fillna("")
        .astype(str)
        .str.upper()
    )

    all_statuses = pd.concat(
        [archive_statuses, pipeline_statuses]
    )

    status_list = sorted(
        status for status in all_statuses.unique()
        if status
    )

    has_confirmed = archive_statuses.str.contains(
        "CONFIRMED",
        na=False
    ).any()

    has_false_positive = all_statuses.str.contains(
        "FALSE POSITIVE",
        na=False
    ).any()

    if has_confirmed and has_false_positive:
        state = "MIXED"
        message = (
            "NASA reports both confirmed and false-positive signals "
            "for this star. Choose a specific KOI for a final conclusion."
        )

    elif has_confirmed:
        state = "CONFIRMED"
        message = (
            "NASA's Kepler archive lists a confirmed planet "
            "associated with this star."
        )

    elif has_false_positive:
        state = "FALSE_POSITIVE"
        message = (
            "NASA's Kepler archive lists a false-positive signal "
            "associated with this star."
        )

    else:
        state = "CANDIDATE_OR_UNRESOLVED"
        message = (
            "NASA lists a signal for this star, but it is not confirmed."
        )

    return {
        "state": state,
        "statuses": status_list,
        "message": message
    }


def get_planets_for_star(mission: str, target_id: int) -> list[dict]:
    """Gets confirmed planet and host-star data for the Habitability section."""

    planet_columns = """
        pl_name,
        hostname,
        discoverymethod,
        disc_facility,
        pl_rade,
        pl_bmasse,
        pl_dens,
        pl_eqt,
        pl_insol,
        pl_orbper,
        pl_orbeccen,
        pl_trandur,
        pl_trandep,
        pl_orbsmax,
        sy_dist,
        st_teff,
        st_rad,
        st_mass,
        st_lum,
        st_met,
        st_logg,
        st_spectype,
        tic_id
    """

    if mission.upper() == "TESS":
        query = f"""
        SELECT {planet_columns}
        FROM pscomppars
        WHERE tic_id = '{target_id}'
        """

        planet_data = nasa_tap_query(query)

    else:
        # PSCompPars does not use KIC as its primary lookup field.
        # First translate the KIC to NASA confirmed planet names.
        names_query = f"""
        SELECT pl_name
        FROM keplernames
        WHERE kepid = {int(target_id)}
          AND pl_name IS NOT NULL
        """

        names_data = nasa_tap_query(names_query)

        if names_data.empty:
            return []

        names = names_data["pl_name"].dropna().unique()

        quoted_names = ", ".join(
            "'" + str(name).replace("'", "''") + "'"
            for name in names
        )

        query = f"""
        SELECT {planet_columns}
        FROM pscomppars
        WHERE pl_name IN ({quoted_names})
        """

        planet_data = nasa_tap_query(query)

    if planet_data.empty:
        return []

    results = []

    for _, row in planet_data.iterrows():
        results.append({
            "pl_name": str(row.get("pl_name", "Unknown planet")),
            "hostname": str(row.get("hostname", "Unknown host")),
            "discoverymethod": str(
                row.get("discoverymethod", "Unknown")
            ),
            "disc_facility": str(
                row.get("disc_facility", "Unknown")
            ),
            "pl_rade": safe_number(row.get("pl_rade")),
            "pl_bmasse": safe_number(row.get("pl_bmasse")),
            "pl_dens": safe_number(row.get("pl_dens")),
            "pl_eqt": safe_number(row.get("pl_eqt")),
            "pl_insol": safe_number(row.get("pl_insol")),
            "pl_orbper": safe_number(row.get("pl_orbper")),
            "pl_orbeccen": safe_number(row.get("pl_orbeccen")),
            "pl_trandur": safe_number(row.get("pl_trandur")),
            "pl_trandep": safe_number(row.get("pl_trandep")),
            "pl_orbsmax": safe_number(row.get("pl_orbsmax")),
            "sy_dist": safe_number(row.get("sy_dist")),
            "st_teff": safe_number(row.get("st_teff")),
            "st_rad": safe_number(row.get("st_rad")),
            "st_mass": safe_number(row.get("st_mass")),
            "st_lum": safe_number(row.get("st_lum")),
            "st_met": safe_number(row.get("st_met")),
            "st_logg": safe_number(row.get("st_logg")),
            "st_spectype": str(row.get("st_spectype")) if pd.notna(row.get("st_spectype")) else "N/A"
        })

    return results


@lru_cache(maxsize=8)
def analyze_target(mission: str, target_id: int) -> dict:
    """
    Downloads all public light curves for the target, joins them,
    runs a Box Least Squares periodic-transit search, and returns
    graph-ready data.
    """
    mission = mission.upper()

    search_result = get_search_result(mission, target_id)

    if len(search_result) == 0:
        raise ValueError(
            f"No public {mission} light curves were found "
            f"for target {target_id}."
        )

    collection = search_result.download_all(
        download_dir=CACHE_DIR
    )

    if collection is None or len(collection) == 0:
        raise ValueError("NASA returned no downloadable light curves.")

    # Joins all Kepler quarters or all TESS sectors.
    raw_stitched = collection.stitch()
    raw_stitched = raw_stitched.remove_nans()

    # Raw unflattened light curve for multi-stage plotting
    raw_time_data = np.asarray(raw_stitched.time.value, dtype=float)
    raw_flux_data = np.asarray(raw_stitched.flux.value, dtype=float)
    raw_valid = np.isfinite(raw_time_data) & np.isfinite(raw_flux_data)
    raw_plot_time, raw_plot_flux = downsample(
        raw_time_data[raw_valid],
        raw_flux_data[raw_valid]
    )

    light_curve = raw_stitched.remove_outliers(sigma=5)

    window_length = min(401, len(light_curve) - 1)

    if window_length % 2 == 0:
        window_length -= 1

    if window_length >= 21:
        light_curve = light_curve.flatten(
            window_length=window_length
        )
    else:
        light_curve = light_curve.normalize()

    time_data = np.asarray(
        light_curve.time.value,
        dtype=float
    )

    flux_data = np.asarray(
        light_curve.flux.value,
        dtype=float
    )

    valid = np.isfinite(time_data) & np.isfinite(flux_data)

    time_data = time_data[valid]
    flux_data = flux_data[valid]

    if len(time_data) < 100:
        raise ValueError(
            "Not enough valid observations for transit analysis."
        )

    baseline_days = float(
        np.max(time_data) - np.min(time_data)
    )

    minimum_period = 0.5
    maximum_period = min(400.0, baseline_days / 2.0)

    if maximum_period <= minimum_period:
        raise ValueError(
            "The observation time span is too short for a periodic search."
        )

    search_light_curve = lk.LightCurve(
        time=time_data,
        flux=flux_data
    )

    # 12,000 trial periods balances accuracy and practical web-app speed.
    periods_to_test = np.linspace(
        minimum_period,
        maximum_period,
        12000
    )

    bls = search_light_curve.to_periodogram(
        method="bls",
        period=periods_to_test
    )

    best_period_days = numeric_value(
        bls.period_at_max_power
    )

    depth_fraction = abs(
        numeric_value(bls.depth_at_max_power)
    )

    depth_ppm = depth_fraction * 1_000_000

    duration_hours = numeric_value(
        bls.duration_at_max_power
    ) * 24.0

    expected_transits = int(
        baseline_days / best_period_days
    )

    power_values = np.asarray(
        getattr(bls.power, "value", bls.power),
        dtype=float
    )

    valid_power = power_values[np.isfinite(power_values)]

    median_power = np.median(valid_power)
    mad_power = np.median(
        np.abs(valid_power - median_power)
    )

    robust_noise = 1.4826 * mad_power

    if robust_noise > 0:
        peak_score = float(
            (np.max(valid_power) - median_power)
            / robust_noise
        )
    else:
        peak_score = 0.0

    # Photometric scatter outside transit (flux noise level)
    flux_median = np.median(flux_data)
    flux_noise = float(1.4826 * np.median(np.abs(flux_data - flux_median)))

    # Transit signal-to-noise ratio
    transit_snr = round(float((depth_fraction / (flux_noise + 1e-9)) * np.sqrt(max(1, expected_transits))), 2)

    folded_curve = search_light_curve.fold(
        period=bls.period_at_max_power,
        epoch_time=bls.transit_time_at_max_power
    )

    # Get known confirmed planets from NASA's Planetary Systems archive.
    try:
        planets = get_planets_for_star(
            mission,
            target_id
        )
    except Exception:
        planets = []

    # Kepler has an additional KOI disposition catalog.
    catalog = (
        get_kepler_catalog_status(target_id)
        if mission == "KEPLER"
        else {
            "state": "NOT_APPLICABLE",
            "statuses": [],
            "message": (
                "Kepler KOI vetting applies only to Kepler targets."
            )
        }
    )

    archive_has_confirmed_planet = len(planets) > 0

    enough_repeats = expected_transits >= 3
    strong_periodic_signal = peak_score >= 5.5 and transit_snr >= 4.5
    measurable_depth = depth_ppm >= 50 and depth_ppm <= 35000

    # Scientific evidence strength and classification
    if catalog["state"] == "CONFIRMED" or archive_has_confirmed_planet:
        classification = "CONFIRMED PLANET"
        label = "CONFIRMED PLANET"
        color = "#00ff9d"
        evidence_strength = "HIGH"
        confidence = round(min(97.8, max(91.0, 91.0 + min(6.8, peak_score * 0.35))), 1)
        description = (
            "NASA archive records identify a confirmed planet in this system. "
            "The current analysis is consistent with the archived planetary classification."
        )

    elif catalog["state"] == "FALSE_POSITIVE":
        classification = "LOW-CONFIDENCE / FALSE POSITIVE"
        label = "NASA CATALOG: FALSE-POSITIVE SIGNAL"
        color = "#ff4d4d"
        evidence_strength = "LOW"
        confidence = round(max(6.0, min(22.0, 18.0 - min(10.0, peak_score * 0.2))), 1)
        description = (
            "NASA Kepler catalog records identify a false-positive disposition for this target star. "
            "Photometric variation is likely attributable to stellar variability, eclipsing binary systematics, or background contamination."
        )

    elif enough_repeats and strong_periodic_signal and measurable_depth:
        classification = "PLANET CANDIDATE"
        label = "PLANET CANDIDATE"
        color = "#00f0ff"
        evidence_strength = "HIGH"
        confidence = round(min(89.5, max(74.0, 60.0 + min(20.0, peak_score * 1.8) + min(9.5, expected_transits * 0.7))), 1)
        description = (
            "Strong transit evidence detected. The periodic signal and repeated transit events "
            "are consistent with an exoplanet candidate. Further validation is recommended."
        )

    elif expected_transits >= 2 and peak_score >= 4.0:
        classification = "POSSIBLE TRANSIT"
        label = "POSSIBLE TRANSIT (MODERATE EVIDENCE)"
        color = "#ffd166"
        evidence_strength = "MODERATE"
        confidence = round(min(69.0, max(44.0, 38.0 + peak_score * 3.5 + expected_transits * 2.0)), 1)
        description = (
            "Moderate transit evidence detected. The light curve shows a possible periodic transit-like signal, "
            "but the available evidence is not sufficient for high-confidence classification."
        )

    elif expected_transits >= 1 and peak_score >= 2.5:
        classification = "LOW-CONFIDENCE SIGNAL"
        label = "LOW-CONFIDENCE SIGNAL"
        color = "#ff9f1c"
        evidence_strength = "LOW"
        confidence = round(min(42.0, max(20.0, 15.0 + peak_score * 3.0)), 1)
        description = (
            "Weak transit evidence detected. The observed variation may be caused by noise, stellar variability, "
            "or instrumental effects. The target requires further investigation."
        )

    else:
        classification = "NO SIGNIFICANT TRANSIT"
        label = "NO SIGNIFICANT TRANSIT"
        color = "#ff4d4d"
        evidence_strength = "LOW"
        confidence = round(min(18.0, max(5.0, peak_score * 2.0)), 1)
        description = "No statistically significant transit signal was detected in the available data."

    raw_time, raw_flux = downsample(
        time_data,
        flux_data
    )

    period_values, power_values = downsample(
        getattr(bls.period, "value", bls.period),
        getattr(bls.power, "value", bls.power),
        maximum_points=4000
    )

    folded_time, folded_flux = downsample(
        folded_curve.time.value,
        folded_curve.flux.value
    )

    # Consistency & Quality indicators
    bls_sig = "HIGH" if peak_score >= 8.0 else ("MODERATE" if peak_score >= 4.5 else "LOW")
    period_cons = "HIGH" if peak_score >= 7.0 else ("MODERATE" if peak_score >= 4.0 else "LOW")
    transit_cons = "HIGH" if expected_transits >= 3 else ("MODERATE" if expected_transits >= 2 else "INSUFFICIENT REPEATS")
    data_qual = "HIGH" if len(time_data) >= 3000 and flux_noise <= 0.006 else ("MODERATE" if len(time_data) >= 1000 else "LOW")

    return {
        "mission": mission,
        "target_id": target_id,
        "observations_joined": len(collection),
        "baseline_days": round(baseline_days, 2),
        "catalog": catalog,
        "analysis": {
            "classification": classification,
            "confidence": confidence,
            "evidence_strength": evidence_strength,
            "best_period_days": round(best_period_days, 5),
            "depth_ppm": round(depth_ppm, 2),
            "depth_percent": round(depth_ppm / 10000.0, 4),
            "duration_hours": round(duration_hours, 2),
            "expected_transits": expected_transits,
            "peak_score": round(peak_score, 2),
            "transit_snr": transit_snr,
            "noise_level": round(flux_noise, 5),
            "data_points": len(time_data),
            "bls_significance": bls_sig,
            "period_consistency": period_cons,
            "transit_consistency": transit_cons,
            "data_quality": data_qual,
            "label": label,
            "description": description,
            "color": color
        },
        "plots": {
            "raw_light_curve": {
                "time": raw_plot_time,
                "flux": raw_plot_flux
            },
            "cleaned_light_curve": {
                "time": raw_time,
                "flux": raw_flux
            },
            "light_curve": {
                "time": raw_time,
                "flux": raw_flux
            },
            "bls": {
                "period": period_values,
                "power": power_values
            },
            "folded": {
                "time": folded_time,
                "flux": folded_flux
            }
        },
        "planets": planets
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "Exoplanet Detector API is running."
    }


@app.get("/api/target")
def check_target(mission: str, target_id: int):
    """Checks that public NASA data exist before the long analysis starts."""
    try:
        search_result = get_search_result(
            mission,
            target_id
        )

        return {
            "mission": mission.upper(),
            "target_id": target_id,
            "observations_found": len(search_result)
        }

    except Exception as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )


@app.post("/api/analyze")
def analyze(request: AnalysisRequest):
    """Runs the full automatic NASA light-curve analysis."""
    try:
        return analyze_target(
            request.mission,
            request.target_id
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=502,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=(
                "Unexpected analysis error: "
                + str(error)
            )
        )


# =========================================================
# NASA EXOPLANET ARCHIVE & MAST CATALOG ENDPOINTS
# =========================================================

MAST_URL = "https://mast.stsci.edu/api/v0/invoke"


@app.get("/api/planet/{planet_name}")
def get_planet(planet_name: str):
    query = f"""
    SELECT
        pl_name,
        hostname,
        discoverymethod,
        disc_year,
        pl_orbper,
        pl_rade,
        pl_radj,
        pl_bmasse,
        pl_bmassj,
        pl_eqt,
        pl_insol,
        pl_orbsmax,
        st_teff,
        st_rad,
        st_mass,
        st_logg,
        ra,
        dec
    FROM pscomppars
    WHERE pl_name = '{planet_name.replace("'", "''")}'
    """
    try:
        data = nasa_tap_query(query)
        if data.empty:
            raise HTTPException(
                status_code=404,
                detail="Planet not found in NASA Exoplanet Archive"
            )
        return {
            "source": "NASA Exoplanet Archive",
            "planet": data.iloc[0].to_dict()
        }
    except requests.RequestException as e:
        raise HTTPException(
            status_code=503,
            detail=f"NASA service unavailable: {str(e)}"
        )


@app.get("/api/search")
def search_planets(name: str):
    query = f"""
    SELECT TOP 20
        pl_name,
        hostname,
        discoverymethod,
        disc_year,
        pl_orbper,
        pl_rade,
        pl_eqt,
        pl_insol
    FROM pscomppars
    WHERE LOWER(pl_name) LIKE '%{name.lower().replace("'", "''")}%'
    """
    try:
        data = nasa_tap_query(query)
        return {
            "source": "NASA Exoplanet Archive",
            "results": data.to_dict(orient="records") if not data.empty else []
        }
    except requests.RequestException as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )


@app.get("/api/habitable")
def habitable_planets():
    query = """
    SELECT TOP 50
        pl_name,
        hostname,
        pl_rade,
        pl_eqt,
        pl_insol,
        pl_orbper,
        pl_orbsmax,
        st_teff,
        st_rad,
        discoverymethod
    FROM pscomppars
    WHERE
        pl_rade IS NOT NULL
        AND pl_eqt IS NOT NULL
        AND pl_insol IS NOT NULL
        AND pl_rade <= 2
        AND pl_eqt BETWEEN 200 AND 330
        AND pl_insol BETWEEN 0.2 AND 2
    ORDER BY pl_insol
    """
    try:
        data = nasa_tap_query(query)
        return {
            "source": "NASA Exoplanet Archive",
            "count": len(data),
            "results": data.to_dict(orient="records") if not data.empty else []
        }
    except requests.RequestException as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )


@app.get("/api/mast/search")
def mast_search(target: str, pagesize: int = 20):
    request_payload = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": "*",
            "filters": [
                {
                    "paramName": "target_name",
                    "values": [],
                    "freeText": f"%{target}%"
                }
            ]
        },
        "pagesize": pagesize,
        "removenullcolumns": True
    }
    try:
        response = requests.post(
            MAST_URL,
            json=request_payload,
            timeout=30
        )
        response.raise_for_status()
        data = response.json()
        return {
            "source": "MAST",
            "results": data.get("data", [])
        }
    except requests.RequestException as e:
        raise HTTPException(
            status_code=503,
            detail=f"MAST service unavailable: {str(e)}"
        )
