"""Model presets for StemExtractor.

Two clearly separated families:

* LOCAL presets - open-source weights that run on the user's PC through the
  `audio-separator` package (UVR5 / MDX-Net / MDX23C / Demucs / RoFormer).
  Weights are downloaded on first use into %LOCALAPPDATA%\\StemExtractor\\models.
* CLOUD presets - algorithms that exist only on MVSEP (ensembles and
  proprietary weights). They are never used unless the user enables the
  optional MVSEP adapter in Settings and supplies their own API token.

Quality notes are coarse and qualitative on purpose: scores change with every
release, see https://mvsep.com/en/algorithms and the MVSEP quality checker for
current numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

LOCAL = "local"
CLOUD = "cloud"

G_VOCAL = "Vocals & instrumental"
G_BAND = "Full band (drums, bass, guitar, piano ...)"
G_KARAOKE = "Karaoke & voices"
G_CLEAN = "Clean-up"
G_CLOUD = "MVSEP cloud (optional)"
GROUP_ORDER = [G_VOCAL, G_BAND, G_KARAOKE, G_CLEAN, G_CLOUD]


@dataclass(frozen=True)
class Preset:
    id: str
    label: str
    kind: str                      # LOCAL or CLOUD
    architecture: str              # human readable family name
    stems: List[str]               # stems the preset produces
    description: str
    speed: str = "medium"          # fast / medium / slow
    quality: str = "high"          # good / high / best
    model_file: Optional[str] = None   # audio-separator model filename (LOCAL)
    mvsep_name: Optional[str] = None   # algorithm name on mvsep.com (CLOUD)
    mvsep_sep_type: Optional[int] = None  # numeric id for the MVSEP API, user supplied
    group: str = "Vocals & instrumental"
    extra: Dict[str, str] = field(default_factory=dict)

    @property
    def is_local(self) -> bool:
        return self.kind == LOCAL


VOCAL_INST = ["Vocals", "Instrumental"]
FOUR_STEM = ["Vocals", "Drums", "Bass", "Other"]
SIX_STEM = ["Vocals", "Drums", "Bass", "Guitar", "Piano", "Other"]

LOCAL_PRESETS: List[Preset] = [
    Preset(
        id="vocals-balanced",
        label="Vocals + Instrumental - Balanced (MelBand RoFormer)",
        kind=LOCAL,
        architecture="MelBand RoFormer (MDXC)",
        stems=VOCAL_INST,
        description="Good all-round vocal/instrumental split. A solid first choice.",
        speed="medium",
        quality="high",
        model_file="model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
    ),
    Preset(
        id="vocals-best",
        label="Vocals + Instrumental - Best quality (BS-RoFormer)",
        kind=LOCAL,
        architecture="BS-RoFormer (MDXC)",
        stems=VOCAL_INST,
        description="Highest-quality open-source vocal split in this list. Slowest on a CPU.",
        speed="slow",
        quality="best",
        model_file="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    ),
    Preset(
        id="vocals-fast",
        label="Vocals + Instrumental - Fast (MDX-Net)",
        kind=LOCAL,
        architecture="MDX-Net (ONNX)",
        stems=VOCAL_INST,
        description="Much faster than RoFormer models, slightly more bleed. Good for quick checks.",
        speed="fast",
        quality="good",
        model_file="UVR-MDX-NET-Inst_HQ_3.onnx",
    ),
    Preset(
        id="vocals-clean",
        label="Vocals only - Clean acapella (Kim Vocal 2)",
        kind=LOCAL,
        architecture="MDX-Net (ONNX)",
        stems=VOCAL_INST,
        description="Tuned for clean lead vocals with little instrument bleed.",
        speed="fast",
        quality="high",
        model_file="Kim_Vocal_2.onnx",
    ),
    Preset(
        id="stems-4",
        group=G_BAND,
        label="4 stems - Vocals, Drums, Bass, Other (Demucs htdemucs_ft)",
        kind=LOCAL,
        architecture="Hybrid Transformer Demucs v4 (fine-tuned)",
        stems=FOUR_STEM,
        description="The classic 4-stem split. Best open-source choice for drums and bass.",
        speed="slow",
        quality="high",
        model_file="htdemucs_ft.yaml",
    ),
    Preset(
        id="stems-4-fast",
        group=G_BAND,
        label="4 stems - Fast (Demucs htdemucs)",
        kind=LOCAL,
        architecture="Hybrid Transformer Demucs v4",
        stems=FOUR_STEM,
        description="About 4x faster than the fine-tuned version, a little lower quality.",
        speed="medium",
        quality="good",
        model_file="htdemucs.yaml",
    ),
    Preset(
        id="stems-6",
        group=G_BAND,
        label="6 stems - adds Guitar and Piano (Demucs htdemucs_6s)",
        kind=LOCAL,
        architecture="Hybrid Transformer Demucs v4 (6 sources)",
        stems=SIX_STEM,
        description="Adds guitar and piano. Those two stems are experimental and can sound rough.",
        speed="medium",
        quality="good",
        model_file="htdemucs_6s.yaml",
    ),
    Preset(
        id="karaoke",
        group=G_KARAOKE,
        label="Karaoke - Lead vocal vs backing vocals (MelBand RoFormer)",
        kind=LOCAL,
        architecture="MelBand RoFormer (MDXC)",
        stems=["Vocals", "Instrumental"],
        description="Splits lead vocal from the rest. Run it on a vocal stem for the best result.",
        speed="medium",
        quality="high",
        model_file="mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
    ),
    Preset(
        id="drumsep",
        group=G_BAND,
        label="Drum kit split - kick, snare, toms, hi-hat, cymbals (MDX23C DrumSep)",
        kind=LOCAL,
        architecture="MDX23C",
        stems=["Kick", "Snare", "Toms", "Hh", "Ride", "Crash"],
        description="Only works on an isolated drum stem. Run the 4-stem preset first.",
        speed="medium",
        quality="good",
        model_file="MDX23C-DrumSep-aufr33-jarredou.ckpt",
    ),
    Preset(
        id="dereverb",
        group=G_CLEAN,
        label="Clean-up - Remove reverb (BS-RoFormer)",
        kind=LOCAL,
        architecture="BS-RoFormer (MDXC)",
        stems=["Noreverb", "Reverb"],
        description="Removes room reverb from a vocal or instrument stem. Noreverb is the cleaned audio, Reverb is the removed reverb.",
        speed="slow",
        quality="high",
        model_file="deverb_bs_roformer_8_384dim_10depth.ckpt",
    ),
    Preset(
        id="bs-sw-6",
        group=G_BAND,
        label="6 stems - Best quality (BS-Roformer SW)",
        kind=LOCAL,
        architecture="BS-Roformer SW (jarredou)",
        stems=SIX_STEM,
        description="Vocals, drums, bass, guitar, piano and other from one large model. Same family MVSEP uses for its 6-stem split. Heavy: expect several minutes per song on a CPU.",
        speed="slow", quality="best",
        model_file="BS-Roformer-SW.ckpt",
    ),
    Preset(
        id="vocals-bigbeta6",
        group=G_VOCAL,
        label="Vocals + Instrumental - Large vocal model (MelBand RoFormer Big Beta 6)",
        kind=LOCAL,
        architecture="MelBand RoFormer Big Beta 6 (unwa)",
        stems=["Vocals", "Other"],
        description="Large community vocal model. Slow on a CPU. The second stem is called Other (everything that is not vocals).",
        speed="slow", quality="best",
        model_file="melband_roformer_big_beta6.ckpt",
    ),
    Preset(
        id="vocals-kimft2",
        group=G_VOCAL,
        label="Vocals + Instrumental - Popular vocal model (MelBand RoFormer Kim FT 2)",
        kind=LOCAL,
        architecture="MelBand RoFormer Kim FT 2 (unwa)",
        stems=["Vocals", "Other"],
        description="A widely used fine-tuned vocal model. The second stem is called Other (everything that is not vocals).",
        speed="slow", quality="high",
        model_file="mel_band_roformer_kim_ft2_unwa.ckpt",
    ),
    Preset(
        id="inst-fullness",
        group=G_VOCAL,
        label="Instrumental - Fuller sound (MelBand RoFormer Fullness V4)",
        kind=LOCAL,
        architecture="MelBand RoFormer Instrumental Fullness V4 (Gabox)",
        stems=VOCAL_INST,
        description="Tuned to keep the instrumental full and rich. May leave faint vocal traces.",
        speed="medium", quality="high",
        model_file="mel_band_roformer_instrumental_fullness_v4_gabox.ckpt",
    ),
    Preset(
        id="inst-bleedless",
        group=G_VOCAL,
        label="Instrumental - Cleaner, less vocal bleed (MelBand RoFormer Bleedless V3)",
        kind=LOCAL,
        architecture="MelBand RoFormer Instrumental Bleedless V3 (Gabox)",
        stems=VOCAL_INST,
        description="Tuned to remove as much vocal as possible. The instrumental can sound a little thinner.",
        speed="medium", quality="high",
        model_file="mel_band_roformer_instrumental_bleedless_v3_gabox.ckpt",
    ),
    Preset(
        id="vocals-mdx23c",
        group=G_VOCAL,
        label="Vocals + Instrumental - Mid-speed all-rounder (MDX23C InstVoc HQ)",
        kind=LOCAL,
        architecture="MDX23C (TFC-TDF-net)",
        stems=VOCAL_INST,
        description="Older but dependable architecture from the MDX23 challenge family.",
        speed="medium", quality="high",
        model_file="MDX23C-8KFFT-InstVoc_HQ.ckpt",
    ),
    Preset(
        id="male-female",
        group=G_KARAOKE,
        label="Voices - Split male and female vocals (BS-RoFormer)",
        kind=LOCAL,
        architecture="BS-RoFormer (aufr33)",
        stems=["Male", "Female"],
        description="Separates male and female voices, e.g. in duets. Run it on a vocal stem for best results.",
        speed="medium", quality="good",
        model_file="bs_roformer_male_female_by_aufr33_sdr_7.2889.ckpt",
    ),
    Preset(
        id="denoise",
        group=G_CLEAN,
        label="Clean-up - Remove noise and hiss (MelBand RoFormer Denoise)",
        kind=LOCAL,
        architecture="MelBand RoFormer Denoise (aufr33)",
        stems=["Dry", "Other"],
        description="Dry is the cleaned audio, Other is the removed noise.",
        speed="medium", quality="high",
        model_file="denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt",
    ),
    Preset(
        id="dereverb-echo",
        group=G_CLEAN,
        label="Clean-up - Remove echo and reverb (MelBand RoFormer De-Echo V2)",
        kind=LOCAL,
        architecture="MelBand RoFormer De-Reverb-Echo V2 (Sucial)",
        stems=["Dry", "No dry"],
        description="Dry is the audio without echo and reverb, No dry is the removed echo and reverb. Works best on a vocal stem.",
        speed="medium", quality="high",
        model_file="dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt",
    ),
    Preset(
        id="crowd",
        group=G_CLEAN,
        label="Clean-up - Remove crowd and applause (MelBand RoFormer Crowd)",
        kind=LOCAL,
        architecture="MelBand RoFormer Crowd (aufr33, viperx)",
        stems=["Other", "Crowd"],
        description="For live recordings. Other is the music without the crowd, Crowd is the removed applause and audience.",
        speed="medium", quality="good",
        model_file="mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
    ),

]

# Algorithms that exist on MVSEP only (names copied from mvsep.com/en/algorithms).
# The numeric sep_type is NOT hard-coded: MVSEP can renumber, so the Settings page
# lets the user paste the number shown on mvsep.com for the algorithm they want.
CLOUD_PRESETS: List[Preset] = [
    Preset(
        id="mvsep-ensemble-vi",
        label="MVSEP Ensemble (vocals, instrum)",
        kind=CLOUD,
        group=G_CLOUD,
        architecture="MVSEP ensemble of BS-RoFormer, MelBand RoFormer and SCNet XL",
        stems=VOCAL_INST,
        description="MVSEP's highest-quality vocal/instrumental ensemble. Cloud only, needs an API token.",
        speed="cloud", quality="best",
        mvsep_name="Ensemble (vocals, instrum)",
    ),
    Preset(
        id="mvsep-ensemble-5",
        label="MVSEP Ensemble (vocals, instrum, bass, drums, other)",
        kind=CLOUD,
        group=G_CLOUD,
        architecture="MVSEP multi-model ensemble (MDX23 lineage)",
        stems=["Vocals", "Instrumental", "Bass", "Drums", "Other"],
        description="Cloud only. Based on the MDX23 challenge-winning ensemble.",
        speed="cloud", quality="best",
        mvsep_name="Ensemble (vocals, instrum, bass, drums, other)",
    ),
    Preset(
        id="mvsep-allin",
        label="MVSEP Ensemble All-In (vocals, bass, drums, piano, guitar, lead/back vocals, other)",
        kind=CLOUD,
        group=G_CLOUD,
        architecture="MVSEP ensemble with extra instrument models",
        stems=["Vocals", "Bass", "Drums", "Piano", "Guitar", "Lead vocals", "Back vocals", "Other"],
        description="Cloud only. The most detailed split MVSEP offers.",
        speed="cloud", quality="best",
        mvsep_name="Ensemble All-In (vocals, bass, drums, piano, guitar, lead/back vocals, other)",
    ),
    Preset(
        id="mvsep-bs-sw",
        label="MVSEP BS Roformer Multi / SW (6 stems)",
        kind=CLOUD,
        group=G_CLOUD,
        architecture="BS-RoFormer SW (MVSEP weights)",
        stems=SIX_STEM,
        description="Cloud only. Six stems from a single large model.",
        speed="cloud", quality="best",
        mvsep_name="BS Roformer Multi (vocals, bass, drums, guitar, piano, other)",
    ),
    Preset(
        id="mvsep-karaoke",
        label="MVSEP Karaoke (lead/back vocals)",
        kind=CLOUD,
        group=G_CLOUD,
        architecture="MelBand RoFormer + SCNet",
        stems=["Lead vocals", "Other"],
        description="Cloud only. MVSEP's lead-vocal extractor.",
        speed="cloud", quality="best",
        mvsep_name="MVSep Karaoke (lead/back vocals)",
    ),
    Preset(
        id="mvsep-drumsep",
        label="MVSEP DrumSep (4-10 drum stems)",
        kind=CLOUD,
        group=G_CLOUD,
        architecture="HDemucs / MDX23C / SCNet XL / RoFormer variants",
        stems=["Kick", "Snare", "Toms", "Hi-hat", "Ride", "Crash"],
        description="Cloud only. Drum-kit separation with the most options.",
        speed="cloud", quality="best",
        mvsep_name="DrumSep (4-10 stems: kick, snare, cymbals, toms, ride, hh, crash)",
    ),
]

# Open-source architectures this app can use, and where each one stands.
ARCHITECTURE_NOTES = [
    ("MDX-Net / MDX23C (UVR5)", "Local", "Fast; moderate bleed. ONNX models run well on CPU."),
    ("Demucs v4 (htdemucs)", "Local", "Best open-source drums/bass; 4 or 6 stems."),
    ("BS-RoFormer / MelBand RoFormer (incl. BS-Roformer SW, 6 stems)", "Local", "Top open-source quality; heavy on CPU."),
    ("SCNet (XL / IHF)", "MVSEP cloud (local via MSST, not bundled)", "Strong vocal models; weights are not in the audio-separator catalog."),
    ("MVSEP ensembles", "MVSEP cloud only", "Combine several models; needs an API token (disabled by default)."),
]

ALL_PRESETS: List[Preset] = LOCAL_PRESETS + CLOUD_PRESETS
_BY_ID = {p.id: p for p in ALL_PRESETS}


def get_preset(preset_id: str) -> Preset:
    try:
        return _BY_ID[preset_id]
    except KeyError:
        raise KeyError(f"Unknown preset: {preset_id!r}") from None


def presets(include_cloud: bool = False) -> List[Preset]:
    return list(ALL_PRESETS if include_cloud else LOCAL_PRESETS)


def groups(include_cloud: bool = False) -> List[str]:
    """Category names in menu order (only categories that have presets)."""
    have = {p.group for p in presets(include_cloud)}
    return [g for g in GROUP_ORDER if g in have]


def presets_in_group(group: str, include_cloud: bool = False) -> List[Preset]:
    return [p for p in presets(include_cloud) if p.group == group]


def flatten_model_names(catalog) -> Set[str]:
    """Collect every model filename found in audio-separator's model list.

    The shape of `Separator.list_supported_model_files()` differs between versions
    (nested dicts of friendly-name -> {filename: ...} or friendly-name -> filename),
    so walk it generically and keep strings that look like model files.
    """
    found: Set[str] = set()
    exts = (".onnx", ".ckpt", ".pth", ".pt", ".yaml", ".yml", ".th")

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str) and k.lower().endswith(exts):
                    found.add(k)
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)
        elif isinstance(node, str) and node.lower().endswith(exts):
            found.add(node.rsplit("/", 1)[-1])

    walk(catalog)
    return found


def availability(catalog_files: Iterable[str]) -> Dict[str, bool]:
    """Which LOCAL presets have their model file in the downloadable catalog."""
    files = set(catalog_files)
    return {p.id: (p.model_file in files) for p in LOCAL_PRESETS}
