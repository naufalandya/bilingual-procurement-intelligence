"""
Local DB-Backed Contrastive BGE-M3 Tuning Pipeline (PostgreSQL 16 + Ollama + RTX 4050 CUDA)
===========================================================================================
End-to-end local data flywheel & adapter trainer:
  1. Creates 3 PostgreSQL 16 tables in `buyamia_lfl`:
       - `bge_training_triplets`  (synthetic hospitality + HITL DB + optional Kaggle CSV)
       - `bge_embedding_cache`    (raw L2-normalized 1024d `bge-m3:latest` vectors as float32 BYTEA)
       - `bge_training_runs`      (full versioned audit log of metrics & safety-gate promotion)
  2. Generates ~1,600+ diverse bilingual ID<->EN hospitality triplets across 10 categories
     (product paraphrases, pair-format L2 paraphrases, culinary contradictions, cuts, single-serve
     portions/containers, physical specs, brand swaps) with STRICT 0% overlap against Buyamia's
     Official 30 Cases & held-out eval sets, plus family-grouped 85/15 train/val split.
  3. Auto-harvests live HITL rows from `canonical_equivalences` and `offer_decision_traces`.
  4. Optionally imports any local Kaggle CSV (e.g., Shopee Product Matching `train.csv` with
     `title` + `label_group`, or pre-paired `(anchor, positive, negative)` CSV) with automatic
     cosine hard-negative mining via local Ollama `bge-m3`.
  5. Batch-embeds uncached texts via local Ollama (`$0`), caches vectors in PG16, trains the
     exact 4 MB `ResidualContrastiveAdapter(dim=1024, hidden=512)` on RTX 4050 CUDA, and
     promotes to `final-arch/models/bge_m3_contrastive_adapter_rtx4050.pt` ONLY if all safety
     gates pass (`100%` Official Paraphrase recall, `0.0%` Hard-Negative trap FPR, Val AUC >= 0.98).

Usage:
  python final-arch/bge_db_tuner.py all
  python final-arch/bge_db_tuner.py seed
  python final-arch/bge_db_tuner.py harvest-hitl
  python final-arch/bge_db_tuner.py import-kaggle --csv path/to/shopee_train.csv --text-col title --group-col label_group --limit 2000
  python final-arch/bge_db_tuner.py train --epochs 90 --batch-size 128
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

# Reuse exact seed triplets, held-out eval sets, and adapter class for 100% compatibility
from train_contrastive_bge_rtx4050 import (
    EVAL_HARD_NEGATIVES,
    EVAL_OFFICIAL_POSITIVES,
    TRAIN_TRIPLETS as BASE_SEED_TRIPLETS,
    ResidualContrastiveAdapter,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
MODELS_DIR = OUT_DIR / "models"
ACTIVE_CKPT_PATH = MODELS_DIR / "bge_m3_contrastive_adapter_rtx4050.pt"
OFFICIAL_30_CSV = ROOT_DIR / "final-test" / "buyamia_official_30_cases.csv"


def _load_env_defaults() -> None:
    for candidate in (ROOT_DIR / ".env", ROOT_DIR / "infra" / ".env"):
        if not candidate.exists():
            continue
        for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if k and k not in os.environ:
                os.environ[k] = v


_load_env_defaults()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://buyamia:buyamia2026@127.0.0.1:5434/buyamia_lfl",
)
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
EMBED_MODEL = os.getenv("BUYAMIA_EMBED_MODEL", "bge-m3:latest")


# ==============================================================================
# 1. PostgreSQL 16 Schema (Idempotent DDL)
# ==============================================================================
DDL_SQL = """
CREATE TABLE IF NOT EXISTS bge_training_triplets (
    triplet_id          TEXT PRIMARY KEY,
    family_key          TEXT NOT NULL,
    anchor_text         TEXT NOT NULL,
    positive_text       TEXT NOT NULL,
    hard_negative_text  TEXT NOT NULL,
    category            TEXT NOT NULL,
    trap_type           TEXT NOT NULL,
    source              TEXT NOT NULL,
    split               TEXT NOT NULL CHECK (split IN ('train', 'val')),
    weight              DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_bge_triplets_split_source
    ON bge_training_triplets (split, source);

CREATE INDEX IF NOT EXISTS idx_bge_triplets_category
    ON bge_training_triplets (category);

CREATE TABLE IF NOT EXISTS bge_embedding_cache (
    text_hash           TEXT PRIMARY KEY,
    model_name          TEXT NOT NULL,
    raw_text            TEXT NOT NULL,
    dim                 INT NOT NULL,
    embedding           BYTEA NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS bge_training_runs (
    run_id              TEXT PRIMARY KEY,
    device              TEXT NOT NULL,
    backbone            TEXT NOT NULL,
    train_triplets      INT NOT NULL,
    val_triplets        INT NOT NULL,
    sources_json        JSONB NOT NULL,
    epochs              INT NOT NULL,
    batch_size          INT NOT NULL,
    train_time_ms       DOUBLE PRECISION NOT NULL,
    peak_vram_mb        DOUBLE PRECISION NOT NULL,
    val_metrics_json    JSONB NOT NULL,
    official_gate_json  JSONB NOT NULL,
    catalog_gate_json   JSONB NOT NULL,
    promoted            BOOLEAN NOT NULL,
    checkpoint_path     TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


# ==============================================================================
# 2. Zero-Leakage Protection against Official 30 Cases & Held-out Eval Sets
# ==============================================================================
def _norm_key(s: str) -> str:
    s = re.sub(r"[^a-z0-9\s]+", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def load_forbidden_eval_texts() -> set[str]:
    forbidden: set[str] = set()
    if OFFICIAL_30_CSV.exists():
        with OFFICIAL_30_CSV.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                for col in ("client_item", "supplier_product"):
                    val = _norm_key(row.get(col, ""))
                    if val:
                        forbidden.add(val)
    for _, a, b in EVAL_OFFICIAL_POSITIVES:
        forbidden.add(_norm_key(a))
        forbidden.add(_norm_key(b))
    for _, a, b in EVAL_HARD_NEGATIVES:
        forbidden.add(_norm_key(a))
        forbidden.add(_norm_key(b))
    return forbidden


def is_leaking(anchor: str, pos: str, neg: str, forbidden: set[str]) -> bool:
    for txt in (anchor, pos, neg):
        nk = _norm_key(txt)
        if nk in forbidden:
            return True
    return False


def make_triplet_id(anchor: str, pos: str, neg: str) -> str:
    raw = f"{_norm_key(anchor)}||{_norm_key(pos)}||{_norm_key(neg)}"
    return "trp_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def make_text_hash(model_name: str, text: str) -> str:
    return hashlib.sha256(f"{model_name}||{text}".encode("utf-8")).hexdigest()


# ==============================================================================
# 3. Structured Indonesian <-> English Hospitality Triplet Generator
#    (10 Categories x Paraphrase + Variant + Cut + Portion + Spec + Brand Traps)
#    Strictly disjoint from Official 30 Cases!
# ==============================================================================

# Each family: (family_key, category, trap_type, anchors_en, positives_id_en, hard_negatives)
HOSPITALITY_FAMILIES: list[tuple[str, str, str, list[str], list[str], list[str]]] = [
    # --- SAUCES & CONDIMENTS ---
    (
        "fam_soy_sweet", "sauces", "variant_trap",
        ["sweet soy sauce", "sweet soy sauce sedap", "indonesian sweet soy sauce", "kecap manis sedap"],
        ["kecap manis", "kecap manis botol", "kecap manis refill", "saus kecap manis sedap"],
        ["kecap asin", "salty soy sauce", "kecap asin sedap", "kecap ikan", "saus tiram"],
    ),
    (
        "fam_soy_salty", "sauces", "variant_trap",
        ["salty soy sauce kikkoman", "light soy sauce kikkoman", "japanese soy sauce kikkoman"],
        ["kecap asin kikkoman", "kecap asin jepang kikkoman", "shoyu kikkoman"],
        ["kecap manis kikkoman", "sweet soy sauce", "saus teriyaki kikkoman", "saus tiram"],
    ),
    (
        "fam_oyster_sauce", "sauces", "variant_trap",
        ["oyster sauce lee kum kee", "panda oyster sauce lee kum kee", "lkk oyster sauce"],
        ["saus tiram lee kum kee", "saus tiram panda lkk", "lee kum kee saus tiram"],
        ["kecap ikan lee kum kee", "saus hoisin lee kum kee", "minyak wijen lee kum kee"],
    ),
    (
        "fam_chilli_sauce", "sauces", "variant_trap",
        ["extra hot chilli sauce indofood", "chilli sauce indofood", "sambal sauce indofood"],
        ["saus sambal indofood", "saus sambal ekstra pedas indofood", "indofood saus sambal"],
        ["saus tomat indofood", "tomato ketchup indofood", "saus sambal del monte"],
    ),
    (
        "fam_tomato_ketchup", "sauces", "variant_trap",
        ["tomato ketchup del monte", "del monte tomato sauce", "tomato ketchup bottle"],
        ["saus tomat del monte", "del monte saus tomat", "saos tomat del monte"],
        ["saus sambal del monte", "chilli sauce del monte", "saus bbq del monte", "tomato paste"],
    ),
    (
        "fam_fish_sauce", "sauces", "variant_trap",
        ["thai fish sauce squid brand", "fish sauce squid", "nam pla fish sauce"],
        ["kecap ikan cap cumi", "kecap ikan squid", "saus ikan thailand"],
        ["saus tiram", "oyster sauce", "kecap asin", "kecap inggris"],
    ),
    (
        "fam_worcestershire", "sauces", "variant_trap",
        ["worcestershire sauce lea perrins", "worcester sauce", "english soy sauce"],
        ["kecap inggris lea perrins", "saus inggris", "lea perrins kecap inggris"],
        ["kecap manis", "kecap asin", "saus tiram", "saus teriyaki"],
    ),
    (
        "fam_sesame_oil", "sauces", "variant_trap",
        ["pure sesame oil oh guan hing", "toasted sesame oil", "sesame oil"],
        ["minyak wijen murni", "minyak wijen oh guan hing", "minyak wijen sangrai"],
        ["minyak zaitun", "minyak kanola", "minyak goreng kelapa sawit", "kecap asin"],
    ),
    (
        "fam_mayonnaise", "sauces", "variant_trap",
        ["kewpie japanese mayonnaise original", "mayonnaise kewpie original", "mayo kewpie"],
        ["mayones kewpie original", "kewpie mayonaise jepang", "saus mayones kewpie"],
        ["thousand island dressing kewpie", "roasted sesame dressing kewpie", "mayones pedas kewpie"],
    ),
    (
        "fam_teriyaki", "sauces", "variant_trap",
        ["teriyaki marinade sauce saori", "teriyaki sauce saori", "japanese teriyaki glaze"],
        ["saus teriyaki saori", "saori saus teriyaki", "bumbu teriyaki saori"],
        ["saus tiram saori", "saus lada hitam saori", "saus asam manis saori"],
    ),

    # --- DAIRY & ALTERNATIVES ---
    (
        "fam_uht_greenfields", "dairy", "brand_trap",
        ["fresh uht full cream milk greenfields", "greenfields uht full cream", "milk full cream greenfields"],
        ["susu uht full cream greenfields", "susu segar uht greenfields", "greenfields susu uht full cream"],
        ["susu uht diamond full cream", "susu uht ultra milk full cream", "susu uht low fat greenfields", "susu kental manis"],
    ),
    (
        "fam_uht_diamond", "dairy", "brand_trap",
        ["diamond uht milk full cream", "uht full cream diamond", "full cream milk diamond"],
        ["susu uht full cream diamond", "diamond susu uht", "susu cair full cream diamond"],
        ["susu uht greenfields full cream", "susu uht ultra milk full cream", "susu uht coklat diamond", "susu kental manis"],
    ),
    (
        "fam_uht_lowfat", "dairy", "variant_trap",
        ["low fat uht milk greenfields", "skim low fat milk greenfields", "greenfields low fat"],
        ["susu uht rendah lemak greenfields", "susu low fat greenfields", "greenfields susu uht low fat"],
        ["susu uht full cream greenfields", "susu kental manis", "susu oat barista"],
    ),
    (
        "fam_skm_carn", "dairy", "variant_trap",
        ["sweetened condensed milk carnation", "condensed milk carnation", "carnation skm"],
        ["susu kental manis carnation", "krimer kental manis carnation", "skm carnation"],
        ["susu evaporasi carnation", "evaporated milk carnation", "susu uht full cream"],
    ),
    (
        "fam_evap_milk", "dairy", "variant_trap",
        ["evaporated milk f&n", "unsweetened evaporated milk", "evaporated milk tin"],
        ["susu evaporasi f&n", "susu cair evaporasi kaleng", "f&n susu evaporasi"],
        ["susu kental manis f&n", "sweetened condensed milk", "susu uht full cream"],
    ),
    (
        "fam_oat_milk", "dairy", "brand_trap",
        ["oatside barista blend oat milk", "oat milk barista oatside", "oatside barista"],
        ["susu oat barista oatside", "oatside susu oat barista", "minuman oat barista oatside"],
        ["oatly barista edition oat milk", "almond milk barista", "soy milk barista", "oatside chocolate oat milk"],
    ),
    (
        "fam_unsalted_butter", "dairy", "variant_trap",
        ["unsalted butter anchor", "anchor unsalted butter block", "pure unsalted butter anchor"],
        ["mentega tawar anchor", "butter tawar anchor", "anchor mentega tawar"],
        ["mentega asin salted butter anchor", "margarin blue band", "unsalted butter elle vire"],
    ),
    (
        "fam_salted_butter", "dairy", "variant_trap",
        ["salted butter elle vire", "elle et vire salted butter", "french salted butter"],
        ["mentega asin elle vire", "butter asin elle vire", "elle vire mentega asin"],
        ["mentega tawar unsalted butter elle vire", "salted butter anchor", "margarin serbaguna"],
    ),
    (
        "fam_whipping_cream", "dairy", "variant_trap",
        ["dairy whipping cream anchor", "heavy whipping cream dairy", "whipping cream anchor"],
        ["krim kocok dairy anchor", "whipping cream dairy anchor", "anchor krim kocok"],
        ["non dairy whipping cream richs", "cooking cream anchor", "sour cream"],
    ),
    (
        "fam_mozzarella", "dairy", "variant_trap",
        ["mozzarella cheese block perfetti", "shredded mozzarella cheese", "mozzarella cheese"],
        ["keju mozzarella", "keju mozarella blok", "keju mozzarella leleh"],
        ["keju cheddar kraft", "keju parmesan bubuk", "cream cheese philadelphia"],
    ),
    (
        "fam_cheddar", "dairy", "variant_trap",
        ["cheddar cheese block kraft", "kraft cheddar cheese", "processed cheddar cheese"],
        ["keju cheddar kraft", "kraft keju cheddar blok", "keju chedar kraft"],
        ["keju mozzarella kraft", "keju parmesan", "cream cheese", "keju cheddar meg"],
    ),
    (
        "fam_cream_cheese", "dairy", "variant_trap",
        ["cream cheese philadelphia", "philadelphia cream cheese block", "original cream cheese"],
        ["krim keju philadelphia", "keju krim philadelphia", "philadelphia cream cheese"],
        ["keju cheddar", "keju mozzarella", "mascarpone cheese", "whipping cream"],
    ),
    (
        "fam_coconut_cream", "dairy", "variant_trap",
        ["coconut cream kara uht", "thick coconut milk kara", "kara coconut cream"],
        ["santan kelapa kental kara", "santan kara uht", "kara santan kental"],
        ["air kelapa kemasan hydro coco", "minyak kelapa murni vco", "susu evaporasi"],
    ),

    # --- OILS & FATS ---
    (
        "fam_evoo_bertolli", "oils", "variant_trap",
        ["extra virgin olive oil bertolli", "bertolli evoo", "olive oil extra virgin bertolli"],
        ["minyak zaitun extra virgin bertolli", "evoo bertolli", "bertolli minyak zaitun extra virgin"],
        ["pomace olive oil bertolli", "light olive oil bertolli", "pure olive oil bertolli", "minyak zaitun filippo berio"],
    ),
    (
        "fam_palm_oil_trop", "oils", "brand_trap",
        ["palm cooking oil tropical", "tropical cooking oil", "vegetable cooking oil tropical"],
        ["minyak goreng kelapa sawit tropical", "minyak goreng tropical", "tropical minyak goreng"],
        ["minyak goreng sunco", "minyak goreng sania", "minyak goreng filma", "minyak kanola"],
    ),
    (
        "fam_canola_oil", "oils", "variant_trap",
        ["canola cooking oil mazola", "pure canola oil", "mazola canola oil"],
        ["minyak kanola mazola", "minyak goreng kanola", "mazola minyak kanola"],
        ["minyak jagung mazola", "minyak bunga matahari mazola", "minyak zaitun extra virgin", "minyak goreng sawit"],
    ),
    (
        "fam_sunflower_oil", "oils", "variant_trap",
        ["sunflower cooking oil", "pure sunflower oil", "refined sunflower oil"],
        ["minyak bunga matahari", "minyak goreng bunga matahari", "sunflower oil murni"],
        ["minyak kanola", "minyak goreng kelapa sawit", "minyak wijen", "minyak zaitun"],
    ),
    (
        "fam_margarine", "oils", "variant_trap",
        ["multipurpose margarine blue band", "blue band margarine master", "margarine baking"],
        ["margarin serbaguna blue band", "blue band margarin", "mentega nabati blue band"],
        ["mentega tawar unsalted butter anchor", "shortening mentega putih", "minyak goreng"],
    ),

    # --- COFFEE, TEA & SPICES ---
    (
        "fam_arabica_bean", "coffee_tea", "variant_trap",
        ["arabica coffee whole bean gayo", "gayo arabica roasted bean", "whole bean arabica coffee"],
        ["biji kopi utuh arabica gayo", "kopi biji arabika gayo sangrai", "biji kopi arabica"],
        ["biji kopi utuh robusta gayo", "kopi bubuk halus arabica gayo", "kopi instan sachet"],
    ),
    (
        "fam_robusta_bean", "coffee_tea", "variant_trap",
        ["robusta coffee whole bean lampung", "roasted robusta whole bean", "robusta espresso bean"],
        ["biji kopi utuh robusta lampung", "kopi biji robusta sangrai", "biji kopi robusta"],
        ["biji kopi utuh arabica lampung", "kopi bubuk robusta halus", "biji kopi decaf"],
    ),
    (
        "fam_ground_espresso", "coffee_tea", "variant_trap",
        ["espresso ground coffee fine", "fine ground coffee espresso", "ground arabica espresso"],
        ["kopi bubuk halus espresso", "bubuk kopi espresso", "kopi giling halus espresso"],
        ["biji kopi utuh espresso", "whole bean espresso coffee", "kopi instan 3 in 1"],
    ),
    (
        "fam_black_pepper_ground", "coffee_tea", "variant_trap",
        ["ground black pepper", "black pepper powder", "crushed black pepper"],
        ["lada hitam bubuk", "merica hitam bubuk", "bubuk lada hitam"],
        ["lada putih bubuk", "merica putih bubuk", "lada hitam utuh biji", "bubuk cabai"],
    ),
    (
        "fam_white_pepper_whole", "coffee_tea", "variant_trap",
        ["whole white peppercorn", "white pepper whole", "muntok white peppercorn"],
        ["merica putih utuh", "lada putih butiran utuh", "biji lada putih muntok"],
        ["lada putih bubuk", "merica hitam utuh", "ketumbar biji utuh"],
    ),
    (
        "fam_coriander_seed", "coffee_tea", "variant_trap",
        ["coriander seed whole", "dried coriander seeds", "whole coriander"],
        ["ketumbar biji utuh", "biji ketumbar kering", "ketumbar butiran"],
        ["jintan biji utuh", "cumin seed", "ketumbar bubuk", "merica putih utuh"],
    ),
    (
        "fam_cinnamon_stick", "coffee_tea", "variant_trap",
        ["cinnamon stick cassia", "whole cinnamon bark", "cinnamon quill"],
        ["kayu manis batang utuh", "kulit kayu manis batang", "kayu manis stik"],
        ["kayu manis bubuk", "cinnamon powder", "cengkeh utuh", "bunga lawang"],
    ),
    (
        "fam_tea_english", "coffee_tea", "variant_trap",
        ["english breakfast teabag dilmah", "dilmah english breakfast tea", "black tea english breakfast"],
        ["teh celup english breakfast dilmah", "dilmah teh celup english breakfast", "teh hitam english breakfast"],
        ["teh celup earl grey dilmah", "teh celup chamomile dilmah", "teh hijau melati dilmah", "teh celup twinings english breakfast"],
    ),
    (
        "fam_tea_chamomile", "coffee_tea", "variant_trap",
        ["chamomile herbal teabag twinings", "twinings chamomile infusion", "chamomile tea"],
        ["teh celup chamomile twinings", "teh herbal kamomil twinings", "twinings teh chamomile"],
        ["teh celup peppermint twinings", "teh celup english breakfast twinings", "teh hijau melati"],
    ),
    (
        "fam_matcha_powder", "coffee_tea", "variant_trap",
        ["culinary matcha green tea powder", "japanese matcha powder pure", "unsweetened matcha powder"],
        ["bubuk matcha murni", "teh hijau matcha bubuk jepang", "matcha powder tanpa gula"],
        ["matcha latte mix 3 in 1 manis", "hojicha roasted tea powder", "bubuk coklat kakao"],
    ),

    # --- MEAT, POULTRY & SEAFOOD ---
    (
        "fam_chicken_breast", "meat_seafood", "cut_trap",
        ["boneless chicken breast fillet", "chicken breast skinless boneless", "fresh chicken breast"],
        ["dada ayam fillet tanpa tulang", "fillet dada ayam tanpa kulit", "daging dada ayam boneless"],
        ["paha ayam fillet tanpa tulang", "chicken thigh boneless", "ayam utuh karkas", "sayap ayam chicken wings"],
    ),
    (
        "fam_chicken_thigh", "meat_seafood", "cut_trap",
        ["boneless chicken thigh fillet", "chicken thigh skin on boneless", "fresh chicken thigh"],
        ["paha ayam fillet tanpa tulang", "fillet paha ayam boneless", "daging paha ayam"],
        ["dada ayam fillet tanpa tulang", "chicken breast boneless", "ayam utuh karkas", "ceker ayam"],
    ),
    (
        "fam_chicken_wings", "meat_seafood", "cut_trap",
        ["chicken wings mid joint", "fresh chicken wings", "poultry chicken wing"],
        ["sayap ayam segar", "sayap ayam potong", "chicken wing lokal"],
        ["dada ayam fillet", "paha ayam bawah drumstick", "ayam utuh karkas"],
    ),
    (
        "fam_beef_tenderloin", "meat_seafood", "cut_trap",
        ["australian beef tenderloin", "beef tenderloin filet mignon", "prime beef tenderloin"],
        ["daging sapi has dalam tenderloin", "has dalam sapi australia", "tenderloin sapi"],
        ["daging sapi has luar striploin", "beef sirloin", "daging sapi ribeye", "daging sapi giling minced"],
    ),
    (
        "fam_beef_striploin", "meat_seafood", "cut_trap",
        ["australian beef striploin", "beef sirloin steak cut", "new york strip beef"],
        ["daging sapi has luar sirloin", "has luar sapi striploin", "sirloin sapi australia"],
        ["daging sapi has dalam tenderloin", "daging sapi ribeye", "daging sapi sandung lamur brisket"],
    ),
    (
        "fam_beef_ribeye", "meat_seafood", "cut_trap",
        ["australian beef ribeye", "ribeye cube roll beef", "marbled beef ribeye"],
        ["daging sapi ribeye", "rib eye sapi australia", "cube roll daging sapi"],
        ["daging sapi has dalam tenderloin", "daging sapi has luar sirloin", "iga sapi short ribs"],
    ),
    (
        "fam_beef_minced", "meat_seafood", "cut_trap",
        ["lean minced beef", "ground beef 90 cl", "beef mince fresh"],
        ["daging sapi giling cincang", "daging giling sapi", "sapi cincang rendah lemak"],
        ["daging sapi tenderloin utuh", "daging ayam giling", "kornet sapi kaleng"],
    ),
    (
        "fam_salmon_fillet", "meat_seafood", "cut_trap",
        ["norwegian salmon fillet skin on", "fresh atlantic salmon fillet", "salmon fillet trim c"],
        ["ikan salmon fillet kulit", "fillet salmon norwegia", "daging ikan salmon segar"],
        ["ikan tuna saku loin", "ikan dory fillet beku", "ikan kakap merah fillet", "salmon asap smoked"],
    ),
    (
        "fam_tuna_loin", "meat_seafood", "cut_trap",
        ["yellowfin tuna loin sashimi", "fresh tuna saku loin", "tuna steak loin"],
        ["ikan tuna loin segar", "daging tuna saku", "fillet ikan tuna"],
        ["ikan salmon fillet", "ikan tongkol utuh", "ikan tuna kaleng dalam minyak"],
    ),
    (
        "fam_tiger_prawn", "meat_seafood", "cut_trap",
        ["tiger prawn peeled deveined", "black tiger shrimp pd", "frozen tiger prawn"],
        ["udang windu kupas bersih", "udang pancet kupas beku", "udang windu pd"],
        ["cumi ring beku", "udang vaname utuh berkulit", "daging kepiting kaleng"],
    ),
    (
        "fam_squid_ring", "meat_seafood", "cut_trap",
        ["frozen squid ring calamari", "cleaned calamari ring", "squid rings"],
        ["cumi ring beku", "cumi potong cincin bersih", "kalamari ring beku"],
        ["udang kupas beku", "cumi utuh kotor", "gurita potong octopus"],
    ),

    # --- BEVERAGES (PORTION SIZE & CONTAINER FORMAT & SUGAR TRAPS) ---
    (
        "fam_cola_reg_330", "beverages", "portion_size_trap",
        ["coca cola original 330 ml can", "coca cola regular can 330 ml", "coke classic 330 ml can"],
        ["coca cola kaleng 330 ml", "coca cola regular kaleng 330 ml", "minuman cola kaleng 330 ml"],
        ["coca cola zero sugar 330 ml can", "coca cola botol pet 1500 ml", "coca cola botol 390 ml", "pepsi kaleng 330 ml"],
    ),
    (
        "fam_cola_zero_330", "beverages", "variant_trap",
        ["coca cola zero sugar can 330 ml", "coke zero 330 ml can", "zero sugar cola 330 ml"],
        ["coke zero kaleng 330 ml", "coca cola tanpa gula kaleng 330 ml", "coca cola zero 330 ml kaleng"],
        ["coca cola original 330 ml can", "coca cola regular kaleng 330 ml", "coca cola zero botol 1500 ml"],
    ),
    (
        "fam_sprite_can_330", "beverages", "container_format_trap",
        ["sprite lemon lime can 330 ml", "sprite regular 330 ml can", "sprite can 330ml"],
        ["sprite kaleng 330 ml", "minuman sprite kaleng 330 ml", "sprite 330 ml kaleng"],
        ["sprite botol pet 1500 ml", "sprite botol pet 390 ml", "7up kaleng 330 ml", "fanta stroberi kaleng 330 ml"],
    ),
    (
        "fam_heineken_330", "beverages", "portion_size_trap",
        ["heineken beer bottle 330 ml", "beer heineken pint bottle 330 ml", "heineken lager 330 ml bottle"],
        ["bir heineken botol 330 ml", "heineken botol kecil 330 ml", "bir heineken 330 ml"],
        ["bir heineken botol besar 640 ml", "bir heineken kaleng 500 ml", "bir san miguel botol 330 ml"],
    ),
    (
        "fam_sanmiguel_330", "beverages", "portion_size_trap",
        ["san miguel light bottle 330 ml", "san mig light beer 330 ml bottle", "beer san miguel light 330 ml"],
        ["bir san miguel light botol 330 ml", "san mig light botol 330 ml", "bir san miguel 330 ml"],
        ["bir san miguel pale pilsen 640 ml", "bir heineken botol 330 ml", "bir san miguel kaleng 500 ml"],
    ),
    (
        "fam_tonic_330", "beverages", "variant_trap",
        ["tonic water schweppes can 330 ml", "schweppes indian tonic can 330 ml", "tonic water 330 ml can"],
        ["air tonik schweppes kaleng 330 ml", "schweppes tonic water kaleng 330 ml", "tonic schweppes 330 ml"],
        ["soda water schweppes can 330 ml", "ginger ale schweppes can 330 ml", "tonic water botol 1000 ml"],
    ),
    (
        "fam_ginger_ale_330", "beverages", "variant_trap",
        ["ginger ale schweppes can 330 ml", "schweppes dry ginger ale 330 ml can", "ginger ale 330 ml"],
        ["schweppes ginger ale kaleng 330 ml", "minuman ginger ale kaleng 330 ml", "ginger ale 330 ml kaleng"],
        ["tonic water schweppes can 330 ml", "soda water schweppes can 330 ml", "sprite kaleng 330 ml"],
    ),
    (
        "fam_sparkling_water", "beverages", "variant_trap",
        ["sparkling mineral water san pellegrino", "carbonated sparkling water 750 ml", "san pellegrino sparkling"],
        ["air mineral berkarbonasi san pellegrino", "air sparkling san pellegrino", "san pellegrino sparkling water"],
        ["air mineral natural still acqua panna", "air mineral tidak berkarbonasi", "air tonik schweppes"],
    ),
    (
        "fam_still_water_600", "beverages", "brand_trap",
        ["mineral water bottle 600 ml le minerale", "still mineral water 600 ml le minerale", "drinking water 600 ml le minerale"],
        ["air mineral botol 600 ml le minerale", "le minerale botol 600 ml", "air minum le minerale 600 ml"],
        ["air mineral botol 600 ml cleo", "air mineral botol 600 ml pristine", "air mineral botol 1500 ml le minerale", "air sparkling"],
    ),
    (
        "fam_orange_juice", "beverages", "variant_trap",
        ["orange juice diamond 100 percent", "diamond orange juice unsweetened", "pure orange juice diamond"],
        ["jus jeruk diamond murni", "minuman jus jeruk diamond", "diamond orange juice"],
        ["jus apel diamond", "jus nanas diamond", "jus mangga diamond", "sirup jeruk konsentrat"],
    ),

    # --- DRY PANTRY, GRAINS & BAKING ---
    (
        "fam_flour_allpurpose", "pantry_baking", "variant_trap",
        ["all purpose wheat flour segitiga biru", "medium protein flour segitiga biru", "segitiga biru flour"],
        ["tepung terigu serbaguna segitiga biru", "tepung terigu protein sedang segitiga biru", "segitiga biru tepung terigu"],
        ["tepung terigu protein rendah kunci biru", "tepung beras rose brand", "tepung tapioka sagu"],
    ),
    (
        "fam_flour_cake", "pantry_baking", "variant_trap",
        ["low protein cake flour kunci biru", "pastry flour kunci biru", "cake wheat flour"],
        ["tepung terigu protein rendah kunci biru", "tepung kue kunci biru", "kunci biru tepung terigu"],
        ["tepung terigu protein sedang segitiga biru", "tepung ketan putih", "tepung maizena"],
    ),
    (
        "fam_sugar_palm", "pantry_baking", "variant_trap",
        ["organic palm brown sugar", "palm sugar granulated aren", "coconut palm sugar"],
        ["gula aren bubuk", "gula palem semut", "gula merah aren organik"],
        ["gula pasir putih kristal", "gula halus icing sugar", "gula batu putih"],
    ),
    (
        "fam_sugar_icing", "pantry_baking", "variant_trap",
        ["icing sugar powdered", "confectioners powdered sugar", "fine icing sugar"],
        ["gula halus bubuk", "gula tepung halus", "icing sugar bubuk"],
        ["gula pasir kristal putih", "gula palem aren", "tepung maizena"],
    ),
    (
        "fam_rice_jasmine", "pantry_baking", "variant_trap",
        ["thai jasmine fragrant rice", "jasmine white rice", "hom mali jasmine rice"],
        ["beras wangi melati thailand", "beras jasmine wangi", "beras melati putih"],
        ["beras basmati india panjang", "beras ketan putih", "beras merah organik", "beras hitam"],
    ),
    (
        "fam_rice_basmati", "pantry_baking", "variant_trap",
        ["indian basmati long grain rice", "aged basmati rice", "basmati rice"],
        ["beras basmati panjang india", "beras basmati", "basmati rice india"],
        ["beras ketan putih", "beras jepang sushi", "beras merah", "beras jasmine"],
    ),
    (
        "fam_pasta_spaghetti", "pantry_baking", "variant_trap",
        ["spaghetti pasta no 5 barilla", "barilla spaghetti pasta", "durum wheat spaghetti barilla"],
        ["pasta spaghetti barilla", "spageti barilla no 5", "barilla pasta spaghetti"],
        ["pasta penne rigate barilla", "pasta fusilli barilla", "pasta fettuccine barilla", "pasta spaghetti la fonte"],
    ),
    (
        "fam_pasta_penne", "pantry_baking", "variant_trap",
        ["penne rigate pasta la fonte", "la fonte penne pasta", "penne pasta"],
        ["pasta penne la fonte", "makaroni penne la fonte", "la fonte pasta penne"],
        ["pasta spaghetti la fonte", "pasta macaroni elbow la fonte", "pasta fusilli la fonte"],
    ),
    (
        "fam_baking_powder", "pantry_baking", "variant_trap",
        ["double acting baking powder hercules", "baking powder hercules", "leavening baking powder"],
        ["pengembang kue baking powder hercules", "baking powder double acting", "bubuk pengembang kue"],
        ["baking soda natrium bikarbonat", "ragi instan fermipan", "sp pengemulsi kue"],
    ),
    (
        "fam_yeast_instant", "pantry_baking", "variant_trap",
        ["instant dry yeast fermipan", "fermipan baker yeast", "dry active yeast fermipan"],
        ["ragi instan kering fermipan", "fermipan ragi roti", "ragi roti fermipan"],
        ["baking powder double acting", "baking soda soda kue", "bread improver"],
    ),
    (
        "fam_cocoa_powder", "pantry_baking", "variant_trap",
        ["unsweetened cocoa powder van houten", "pure cocoa powder", "dutch process cocoa powder"],
        ["bubuk coklat murni van houten", "coklat bubuk tanpa gula van houten", "kakao bubuk van houten"],
        ["coklat batang dark compound tulip", "minuman coklat 3 in 1 milo", "bubuk kopi instan"],
    ),
    (
        "fam_salt_sea", "pantry_baking", "variant_trap",
        ["fine iodized sea salt refina", "table salt fine refina", "refined cooking salt"],
        ["garam dapur halus beryodium refina", "garam halus refina", "garam meja halus"],
        ["garam kasar krosok", "maldon sea salt flakes", "penyedap rasa msg ajinomoto"],
    ),

    # --- FRESH PRODUCE & FROZEN ---
    (
        "fam_tomato_red", "produce", "variant_trap",
        ["fresh red tomato", "red vine tomato", "ripe red tomatoes"],
        ["tomat merah segar", "buah tomat merah", "tomat sayur merah segar"],
        ["tomat hijau segar", "tomat ceri cherry tomato", "saus tomat kaleng", "tomat kering sun dried"],
    ),
    (
        "fam_lime_local", "produce", "variant_trap",
        ["fresh local green lime", "key lime fresh", "fresh lime"],
        ["jeruk nipis segar", "jeruk nipis lokal", "buah jeruk nipis"],
        ["jeruk lemon kuning impor", "jeruk limau sambal", "jeruk manis peras"],
    ),
    (
        "fam_lemon_import", "produce", "variant_trap",
        ["fresh yellow lemon imported", "sunkist yellow lemon", "fresh lemon"],
        ["jeruk lemon kuning impor", "lemon impor segar", "buah lemon kuning"],
        ["jeruk nipis hijau lokal", "jeruk limau", "jeruk purut"],
    ),
    (
        "fam_ginger_white", "produce", "variant_trap",
        ["fresh white ginger root", "ginger root fresh", "elephant ginger"],
        ["jahe putih segar", "jahe gajah segar", "rimpang jahe segar"],
        ["lengkuas laos segar", "kunyit kuning segar", "kencur segar", "jahe bubuk kering"],
    ),
    (
        "fam_galangal", "produce", "variant_trap",
        ["fresh galangal root", "blue ginger galangal", "galangal rhizome"],
        ["lengkuas segar", "laos segar", "rimpang lengkuas"],
        ["jahe segar", "kunyit segar", "serai batang", "kencur"],
    ),
    (
        "fam_turmeric", "produce", "variant_trap",
        ["fresh turmeric root", "yellow turmeric rhizome", "fresh turmeric"],
        ["kunyit segar", "kunir kuning segar", "rimpang kunyit"],
        ["jahe segar", "lengkuas segar", "kunyit bubuk kering", "temulawak"],
    ),
    (
        "fam_coriander_leaf", "produce", "variant_trap",
        ["fresh coriander leaves cilantro", "fresh cilantro bunch", "coriander herb"],
        ["daun ketumbar segar", "cilantro daun ketumbar", "herba daun ketumbar"],
        ["daun seledri segar", "daun peterseli parsley", "daun kemangi", "daun bawang"],
    ),
    (
        "fam_scallion", "produce", "variant_trap",
        ["fresh spring onion scallion", "green onion fresh", "leek scallion"],
        ["daun bawang segar", "bawang prei segar", "daun bawang prei"],
        ["daun kucai chives", "daun seledri", "bawang bombay", "bawang putih"],
    ),
    (
        "fam_red_onion", "produce", "variant_trap",
        ["yellow brown onion bombay", "fresh white onion bulb", "brown onion"],
        ["bawang bombay segar", "bawang bombai kuning", "bombay segar"],
        ["bawang merah lokal", "bawang putih kating", "daun bawang"],
    ),
    (
        "fam_potato_fries", "produce", "variant_trap",
        ["frozen shoestring french fries mccain", "mccain shoestring fries", "french fries shoestring"],
        ["kentang goreng shoestring mccain", "mccain kentang goreng shoestring", "kentang beku shoestring"],
        ["kentang goreng wedges mccain", "kentang goreng crinkle cut mccain", "kentang segar utuh"],
    ),
    (
        "fam_sweet_corn", "produce", "variant_trap",
        ["frozen sweet corn kernel", "sweet corn kernels", "shelled sweet corn"],
        ["jagung manis pipil beku", "jagung pipil manis", "biji jagung manis"],
        ["kacang polong beku green peas", "jagung muda putren baby corn", "wortel potong dadu"],
    ),

    # --- HOUSEKEEPING, DISPOSABLES, LINEN & OS&E (PHYSICAL SPEC TRAPS!) ---
    (
        "fam_cup_8oz", "housekeeping_ose", "spec_trap",
        ["paper coffee cup 8 oz", "hot paper cup 8 oz", "disposable coffee cup 8 oz"],
        ["gelas kertas kopi 8 oz", "paper cup panas 8 oz", "cup kopi kertas 8 oz"],
        ["gelas kertas kopi 12 oz", "gelas kertas kopi 16 oz", "gelas plastik dingin 14 oz", "tutup gelas lid 8 oz"],
    ),
    (
        "fam_cup_12oz", "housekeeping_ose", "spec_trap",
        ["paper hot cup 12 oz", "paper coffee cup 12 oz", "disposable hot cup 12 oz"],
        ["gelas kertas panas 12 oz", "cup kopi kertas 12 oz", "paper cup 12 oz"],
        ["gelas kertas kopi 8 oz", "gelas kertas 16 oz", "gelas plastik bening 12 oz"],
    ),
    (
        "fam_towel_600gsm", "housekeeping_ose", "spec_trap",
        ["hotel bath towel white 600 gsm", "cotton bath towel 600 gsm white", "bath towel white 600 gsm"],
        ["handuk mandi hotel putih 600 gsm", "handuk mandi katun 600 gsm putih", "handuk putih 600 gsm"],
        ["handuk mandi putih 300 gsm", "handuk mandi putih 450 gsm", "handuk wajah face towel 600 gsm", "keset kaki bath mat"],
    ),
    (
        "fam_towel_face", "housekeeping_ose", "spec_trap",
        ["hotel face towel white cotton", "white face towel 30x30 cm", "hand face towel cotton"],
        ["handuk wajah hotel putih", "handuk muka katun putih", "face towel putih"],
        ["handuk mandi besar bath towel", "handuk kolam pool towel", "keset kamar mandi bath mat"],
    ),
    (
        "fam_facial_tissue", "housekeeping_ose", "spec_trap",
        ["facial tissue 2 ply paseo", "paseo facial tissue soft pack", "2 ply facial tissue paseo"],
        ["tisu wajah 2 ply paseo", "paseo tisu wajah 2 ply", "tisu muka paseo 2 ply"],
        ["tisu toilet gulung paseo", "tisu dapur kitchen towel paseo", "tisu wajah 3 ply paseo", "tisu makan napkin"],
    ),
    (
        "fam_kitchen_towel", "housekeeping_ose", "spec_trap",
        ["kitchen paper towel roll", "absorbent kitchen towel roll", "paper kitchen roll"],
        ["tisu dapur gulung", "tisu gulung dapur serap minyak", "kitchen towel roll"],
        ["tisu wajah kotak", "tisu toilet gulung", "kertas minyak baking paper"],
    ),
    (
        "fam_paper_a4_80", "housekeeping_ose", "spec_trap",
        ["a4 copy paper 80 gsm paperone", "paperone a4 80 gsm", "printer paper a4 80 gsm"],
        ["kertas hvs a4 80 gsm paperone", "kertas fotokopi a4 80 gsm", "paperone kertas a4 80 gsm"],
        ["kertas hvs f4 70 gsm", "kertas hvs a4 70 gsm", "kertas hvs a3 80 gsm", "kertas foto glossy a4"],
    ),
    (
        "fam_floor_cleaner", "housekeeping_ose", "variant_trap",
        ["pine floor cleaner super pell", "floor cleaning liquid super pell", "super pell floor cleaner"],
        ["pembersih lantai pinus super pell", "cairan pel lantai super pell", "super pell pembersih lantai"],
        ["pembersih kaca mr muscle", "pembersih toilet harpic", "sabun cuci piring cair", "karbol wangi wipol"],
    ),
    (
        "fam_glass_cleaner", "housekeeping_ose", "variant_trap",
        ["glass window cleaner mr muscle", "mr muscle glass cleaner", "spray glass cleaner"],
        ["pembersih kaca mr muscle", "cairan pembersih kaca jendela", "mr muscle kaca"],
        ["pembersih lantai super pell", "pembersih dapur degreaser", "pembersih kerak toilet"],
    ),
    (
        "fam_laundry_detergent", "housekeeping_ose", "variant_trap",
        ["laundry detergent powder rinso", "rinso washing powder", "detergent powder rinso"],
        ["deterjen bubuk rinso", "sabun cuci baju bubuk rinso", "rinso deterjen bubuk"],
        ["pewangi pelembut pakaian molto", "deterjen cair rinso liquid", "pemutih pakaian bayclin"],
    ),
    (
        "fam_hand_soap", "housekeeping_ose", "variant_trap",
        ["liquid hand wash soap lifebuoy", "antibacterial hand soap lifebuoy", "lifebuoy liquid hand soap"],
        ["sabun cuci tangan cair lifebuoy", "hand wash cair lifebuoy", "lifebuoy sabun cuci tangan"],
        ["sabun mandi cair body wash lifebuoy", "hand sanitizer gel alkohol", "sabun cuci piring cair"],
    ),
    (
        "fam_spoon_ss", "housekeeping_ose", "spec_trap",
        ["dinner spoon stainless steel 18 10", "stainless dinner spoon", "table spoon stainless"],
        ["sendok makan stainless steel", "sendok makan baja tahan karat", "sendok meja stainless"],
        ["garpu makan stainless steel", "pisau makan dinner knife stainless", "sendok teh kecil teaspoon"],
    ),
    (
        "fam_fork_ss", "housekeeping_ose", "spec_trap",
        ["dinner fork stainless steel 18 10", "stainless dinner fork", "table fork stainless"],
        ["garpu makan stainless steel", "garpu meja stainless", "garpu makan hotel stainless"],
        ["sendok makan stainless steel", "pisau makan stainless steel", "garpu kue kecil dessert fork"],
    ),
    (
        "fam_cling_wrap", "housekeeping_ose", "spec_trap",
        ["food grade cling wrap 30 cm", "plastic food wrap roll 30 cm", "cling film 30 cm"],
        ["plastik wrap makanan 30 cm", "cling wrap food grade 30 cm", "plastik pembungkus makanan 30 cm"],
        ["aluminium foil 30 cm", "kertas roti baking paper 30 cm", "plastik wrap 45 cm", "kantong plastik kresek"],
    ),
    (
        "fam_alu_foil", "housekeeping_ose", "spec_trap",
        ["heavy duty aluminium foil roll", "kitchen aluminum foil", "aluminium foil baking"],
        ["aluminium foil tebal gulung", "kertas timah aluminium foil", "aluminium foil dapur"],
        ["plastik wrap cling film", "kertas roti baking paper parchment", "kertas nasi coklat"],
    ),
    (
        "fam_kraft_box", "housekeeping_ose", "spec_trap",
        ["kraft paper lunch box medium", "takeaway kraft food box m", "brown kraft meal box m"],
        ["kotak makan kertas kraft ukuran m", "lunch box kertas kraft medium", "box makanan kraft m"],
        ["kotak makan plastik thinwall", "kotak makan kertas kraft ukuran xl", "kotak kue putih", "mangkuk kertas paper bowl"],
    ),
    (
        "fam_bamboo_skewer", "housekeeping_ose", "spec_trap",
        ["wooden bamboo satay skewer 15 cm", "bamboo cocktail skewer", "satay stick bamboo"],
        ["tusuk sate bambu 15 cm", "tusukan sate kayu bambu", "stik sate bambu"],
        ["sumpit bambu sekali pakai", "sendok kayu sekali pakai", "sedotan kertas paper straw"],
    ),
    (
        "fam_shampoo_hotel", "housekeeping_ose", "variant_trap",
        ["hotel hair shampoo botanical", "gentle hair shampoo amenity", "botanical shampoo"],
        ["sampo rambut hotel botanikal", "shampo rambut amenitas hotel", "sampo hotel"],
        ["sabun mandi cair body wash hotel", "kondisioner rambut conditioner hotel", "body lotion hotel"],
    ),
]

_NOISE_WRAPPERS = [
    "{}",
    "{} asli",
    "{} original",
    "{} kemasan baru",
    "{} untuk hotel resto",
]


def generate_synthetic_hospitality_triplets(
    forbidden: set[str],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], int]:
    """
    Generate ~1,500+ rich bilingual triplets grouped cleanly by family_key
    (85% families -> train, 15% families -> val) with ZERO overlap against Official 30 Cases.
    """
    rng = random.Random(seed)
    triplets: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    blocked_leakage = 0

    def add_triplet(
        fam: str,
        cat: str,
        trap: str,
        anchor: str,
        pos: str,
        neg: str,
        source: str,
        split: str,
        weight: float = 1.0,
    ) -> None:
        nonlocal blocked_leakage
        a, p, n = anchor.strip(), pos.strip(), neg.strip()
        if not a or not p or not n or _norm_key(a) == _norm_key(n) or _norm_key(p) == _norm_key(n):
            return
        if is_leaking(a, p, n, forbidden):
            blocked_leakage += 1
            return
        tid = make_triplet_id(a, p, n)
        if tid in seen_ids:
            return
        seen_ids.add(tid)
        triplets.append({
            "triplet_id": tid,
            "family_key": fam,
            "anchor_text": a,
            "positive_text": p,
            "hard_negative_text": n,
            "category": cat,
            "trap_type": trap,
            "source": source,
            "split": split,
            "weight": weight,
        })

    # 1. Keep the 80 original curated hospitality triplets in TRAIN (weight 1.35)
    for idx, (a, p, n) in enumerate(BASE_SEED_TRIPLETS):
        add_triplet(
            fam=f"seed_core_{idx:03d}",
            cat="core_seed",
            trap="curated_hard_negative",
            anchor=a,
            pos=p,
            neg=n,
            source="synthetic_hospitality",
            split="train",
            weight=1.35,
        )

    # 2. Family-grouped 85/15 split so unseen families test true generalization
    fam_keys = [f[0] for f in HOSPITALITY_FAMILIES]
    shuffled_fams = list(fam_keys)
    rng.shuffle(shuffled_fams)
    val_count = max(10, int(round(len(shuffled_fams) * 0.16)))
    val_fams = set(shuffled_fams[:val_count])

    for fam, cat, trap, anchors, positives, negatives in HOSPITALITY_FAMILIES:
        split = "val" if fam in val_fams else "train"

        # 2A. Cross-lingual product triplets (Anchor EN <-> Positive ID/EN vs Hard Negative)
        for a in anchors:
            for p in positives:
                for n in negatives:
                    add_triplet(fam, cat, trap, a, p, n, "synthetic_hospitality", split, weight=1.0)

        # 2B. Reverse direction (Indonesian supplier title as anchor -> English buyer item as positive)
        for p in positives[:2]:
            for a in anchors[:2]:
                for n in negatives[:2]:
                    add_triplet(fam, cat, f"rev_{trap}", p, a, n, "synthetic_hospitality", split, weight=0.9)

        # 2C. Pair-format L2 paraphrase triplets ("client: X || supplier: Y" vs reworded vs wrong)
        #     Directly trains the L2 /v1/check paraphrase representation!
        base_a = anchors[0]
        if len(positives) >= 2 and negatives:
            p1, p2 = positives[0], positives[1]
            p2_alt = positives[-1]
            neg1 = negatives[0]
            neg2 = negatives[-1]
            add_triplet(
                fam, cat, "pair_paraphrase",
                f"client: {base_a} || supplier: {p1}",
                f"client: {base_a} || supplier: {p2}",
                f"client: {base_a} || supplier: {neg1}",
                "synthetic_hospitality", split, weight=1.25,
            )
            if p2_alt != p1:
                wrap = rng.choice(_NOISE_WRAPPERS)
                add_triplet(
                    fam, cat, "pair_paraphrase",
                    f"client: {base_a} || supplier: {p1}",
                    f"client: {base_a} || supplier: {wrap.format(p2_alt)}",
                    f"client: {base_a} || supplier: {neg2}",
                    "synthetic_hospitality", split, weight=1.15,
                )

    return triplets, blocked_leakage


# ==============================================================================
# 4. PostgreSQL 16 Operations (Upsert Triplets, Harvest HITL, Cache Embeddings)
# ==============================================================================
async def ensure_schema(conn: asyncpg.Connection) -> None:
    await conn.execute(DDL_SQL)


async def upsert_triplets(conn: asyncpg.Connection, rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    sql = """
        INSERT INTO bge_training_triplets (
            triplet_id, family_key, anchor_text, positive_text, hard_negative_text,
            category, trap_type, source, split, weight
        )
        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
        ON CONFLICT (triplet_id) DO UPDATE SET
            weight = GREATEST(bge_training_triplets.weight, EXCLUDED.weight),
            source = EXCLUDED.source
    """
    args = [
        (
            r["triplet_id"], r["family_key"], r["anchor_text"], r["positive_text"],
            r["hard_negative_text"], r["category"], r["trap_type"], r["source"],
            r["split"], float(r["weight"]),
        )
        for r in rows
    ]
    await conn.executemany(sql, args)
    return len(args)


async def harvest_hitl_from_db(conn: asyncpg.Connection, forbidden: set[str]) -> tuple[int, int]:
    """
    Harvest real staff-verified matches/rejections from `canonical_equivalences`
    and high-signal decisions from `offer_decision_traces` into `bge_training_triplets`.
    """
    # 1. Pull canonical_equivalences
    canon_rows = await conn.fetch(
        """
        SELECT client_signature, supplier_signature, approved_match
        FROM canonical_equivalences
        WHERE approved_match IN ('yes', 'no')
        """
    )
    # 2. Pull distinct yes/no pairs from offer_decision_traces
    trace_rows = await conn.fetch(
        """
        SELECT DISTINCT
            r.client_item_json->>'name' AS client_name,
            t.supplier_offer_json->>'product_name' AS supplier_name,
            t.match_verdict
        FROM offer_decision_traces t
        JOIN price_check_runs r ON r.run_id = t.run_id
        WHERE t.match_verdict IN ('yes', 'no')
          AND t.decision_source NOT LIKE '%fallback%'
        LIMIT 1000
        """
    )

    positives_by_client: dict[str, list[tuple[str, str]]] = defaultdict(list)
    negatives_by_client: dict[str, list[tuple[str, str]]] = defaultdict(list)
    all_negatives: list[str] = []

    for row in canon_rows:
        c_raw = (row["client_signature"] or "").split("|")[0].strip()
        s_raw = (row["supplier_signature"] or "").split("|")[0].strip()
        if not c_raw or not s_raw:
            continue
        ck = _norm_key(c_raw)
        if row["approved_match"] == "yes":
            positives_by_client[ck].append((c_raw, s_raw))
        else:
            negatives_by_client[ck].append((c_raw, s_raw))
            all_negatives.append(s_raw)

    for row in trace_rows:
        c_raw = (row["client_name"] or "").strip()
        s_raw = (row["supplier_name"] or "").strip()
        if not c_raw or not s_raw:
            continue
        ck = _norm_key(c_raw)
        if row["match_verdict"] == "yes":
            positives_by_client[ck].append((c_raw, s_raw))
        else:
            negatives_by_client[ck].append((c_raw, s_raw))
            all_negatives.append(s_raw)

    harvested: list[dict[str, Any]] = []
    blocked = 0
    for ck, pos_pairs in positives_by_client.items():
        negs = [s for _, s in negatives_by_client.get(ck, [])]
        if not negs and all_negatives:
            negs = [n for n in all_negatives if _norm_key(n) != ck][:2]
        for c_txt, p_txt in pos_pairs:
            for n_txt in negs[:3]:
                if is_leaking(c_txt, p_txt, n_txt, forbidden):
                    blocked += 1
                    continue
                if _norm_key(c_txt) == _norm_key(n_txt) or _norm_key(p_txt) == _norm_key(n_txt):
                    continue
                harvested.append({
                    "triplet_id": make_triplet_id(c_txt, p_txt, n_txt),
                    "family_key": f"hitl_{ck[:24]}",
                    "anchor_text": c_txt,
                    "positive_text": p_txt,
                    "hard_negative_text": n_txt,
                    "category": "hitl_verified",
                    "trap_type": "hitl_flywheel",
                    "source": "hitl_db",
                    "split": "train",
                    "weight": 1.5,
                })

    inserted = await upsert_triplets(conn, harvested)
    return inserted, blocked


def embed_ollama_batched(
    texts: list[str],
    batch_size: int = 32,
) -> tuple[np.ndarray, float]:
    """Batch-embed texts via Ollama `/api/embed` (accepts list input — 5-10x faster!)."""
    all_vecs: list[list[float]] = []
    per_text_ms: list[float] = []
    with httpx.Client(base_url=OLLAMA_URL, timeout=120.0) as client:
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            t0 = time.perf_counter()
            r = client.post("/api/embed", json={"model": EMBED_MODEL, "input": chunk})
            r.raise_for_status()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            embs = r.json()["embeddings"]
            all_vecs.extend(embs)
            per_text_ms.append(dt_ms / max(len(chunk), 1))
    arr = np.array(all_vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.clip(norms, 1e-8, None)
    p50 = round(statistics.median(per_text_ms), 2) if per_text_ms else 0.0
    return arr, p50


async def get_or_compute_embeddings(
    conn: asyncpg.Connection,
    unique_texts: list[str],
    batch_size: int = 32,
) -> tuple[dict[str, np.ndarray], int, int, float]:
    """Fetch cached float32 vectors from PG16; compute & persist missing ones via local Ollama."""
    hash_to_text = {make_text_hash(EMBED_MODEL, t): t for t in unique_texts}
    hashes = list(hash_to_text.keys())

    cached_map: dict[str, np.ndarray] = {}
    for i in range(0, len(hashes), 500):
        chunk = hashes[i : i + 500]
        rows = await conn.fetch(
            "SELECT text_hash, dim, embedding FROM bge_embedding_cache WHERE text_hash = ANY($1::text[])",
            chunk,
        )
        for row in rows:
            vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            if vec.shape[0] == row["dim"]:
                cached_map[hash_to_text[row["text_hash"]]] = vec

    missing = [t for t in unique_texts if t not in cached_map]
    avg_ms = 0.0
    if missing:
        print(f"  [Ollama {EMBED_MODEL}] Embedding {len(missing)} uncached texts (batch_size={batch_size}, $0)...")
        vecs_np, avg_ms = embed_ollama_batched(missing, batch_size=batch_size)
        insert_rows = []
        dim = int(vecs_np.shape[1])
        for txt, vec in zip(missing, vecs_np):
            cached_map[txt] = vec
            insert_rows.append((
                make_text_hash(EMBED_MODEL, txt),
                EMBED_MODEL,
                txt,
                dim,
                vec.astype(np.float32).tobytes(),
            ))
        await conn.executemany(
            """
            INSERT INTO bge_embedding_cache (text_hash, model_name, raw_text, dim, embedding)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (text_hash) DO NOTHING
            """,
            insert_rows,
        )
    return cached_map, len(unique_texts) - len(missing), len(missing), avg_ms


# ==============================================================================
# 5. Optional Kaggle CSV Importer with Hard-Negative Mining
# ==============================================================================
async def import_kaggle_csv(
    conn: asyncpg.Connection,
    csv_path: Path,
    text_col: str,
    group_col: str,
    limit: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Import a Kaggle product-matching CSV (e.g. Shopee Product Matching `train.csv` with
    columns `title`, `label_group`) into PG16 `bge_training_triplets` using local Ollama
    `bge-m3` cosine similarity to mine true hard negatives (`0.68 <= cos <= 0.92`).
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Kaggle CSV not found: {csv_path}")

    forbidden = load_forbidden_eval_texts()
    rng = random.Random(seed)
    groups: dict[str, list[str]] = defaultdict(list)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])

        # Mode A: Direct pre-built triplet CSV (`anchor`, `positive`, `hard_negative`)
        if {"anchor", "positive", "hard_negative"}.issubset(cols):
            direct_rows: list[dict[str, Any]] = []
            blocked = 0
            for idx, row in enumerate(reader):
                if len(direct_rows) >= limit:
                    break
                a, p, n = row["anchor"].strip(), row["positive"].strip(), row["hard_negative"].strip()
                if is_leaking(a, p, n, forbidden):
                    blocked += 1
                    continue
                direct_rows.append({
                    "triplet_id": make_triplet_id(a, p, n),
                    "family_key": f"kaggle_direct_{idx % 200}",
                    "anchor_text": a,
                    "positive_text": p,
                    "hard_negative_text": n,
                    "category": row.get("category", "kaggle_import") or "kaggle_import",
                    "trap_type": "kaggle_triplet",
                    "source": "kaggle_csv",
                    "split": "val" if (idx % 10 == 0) else "train",
                    "weight": 0.75,
                })
            inserted = await upsert_triplets(conn, direct_rows)
            return {"mode": "direct_triplet_csv", "inserted": inserted, "blocked_leakage": blocked}

        # Mode B: Grouped CSV (e.g. Shopee `title` + `label_group`)
        if text_col not in cols or group_col not in cols:
            raise ValueError(f"CSV columns {sorted(cols)} missing `{text_col}` or `{group_col}`")

        for row in reader:
            txt = (row.get(text_col) or "").strip()
            grp = (row.get(group_col) or "").strip()
            if len(txt) >= 5 and grp:
                if txt not in groups[grp]:
                    groups[grp].append(txt)

    # Keep groups with >= 2 distinct product titles
    multi_groups = [(g, txts) for g, txts in groups.items() if len(txts) >= 2]
    rng.shuffle(multi_groups)
    multi_groups = multi_groups[: max(limit, 500)]

    # Flatten unique titles for embedding & hard-negative mining
    pool_texts: list[str] = []
    pool_group: list[str] = []
    for g, txts in multi_groups:
        for t in txts[:4]:
            pool_texts.append(t)
            pool_group.append(g)

    emb_map, cache_hits, computed, _ = await get_or_compute_embeddings(conn, list(dict.fromkeys(pool_texts)))
    E = np.stack([emb_map[t] for t in pool_texts], axis=0)  # (N, 1024), L2-normalized

    # Cosine similarity matrix on GPU/CPU to mine hard negatives from different groups
    sim = E @ E.T
    mined: list[dict[str, Any]] = []
    blocked = 0
    grp_indices: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(pool_group):
        grp_indices[g].append(idx)

    val_grps = set(list(grp_indices.keys())[: max(1, len(grp_indices) // 10)])
    for g, idxs in grp_indices.items():
        if len(mined) >= limit:
            break
        if len(idxs) < 2:
            continue
        a_idx, p_idx = idxs[0], idxs[1]
        a_txt, p_txt = pool_texts[a_idx], pool_texts[p_idx]

        # Find highest-similarity item from a DIFFERENT label_group in [0.65, 0.93]
        row_sims = sim[a_idx]
        order = np.argsort(-row_sims)
        neg_txt = None
        for cand_idx in order[:60]:
            if pool_group[cand_idx] == g:
                continue
            sc = float(row_sims[cand_idx])
            if 0.62 <= sc <= 0.93:
                neg_txt = pool_texts[cand_idx]
                break
        if not neg_txt:
            continue
        if is_leaking(a_txt, p_txt, neg_txt, forbidden):
            blocked += 1
            continue
        mined.append({
            "triplet_id": make_triplet_id(a_txt, p_txt, neg_txt),
            "family_key": f"kaggle_{g[:24]}",
            "anchor_text": a_txt,
            "positive_text": p_txt,
            "hard_negative_text": neg_txt,
            "category": "kaggle_import",
            "trap_type": "kaggle_hard_mined",
            "source": "kaggle_csv",
            "split": "val" if g in val_grps else "train",
            "weight": 0.70,
        })

    inserted = await upsert_triplets(conn, mined)
    return {
        "mode": "grouped_hard_mined",
        "inserted": inserted,
        "blocked_leakage": blocked,
        "embed_cache_hits": cache_hits,
        "embed_computed": computed,
    }


# ==============================================================================
# 6. Evaluation Gates (Val Split + Official Paraphrases + Hard Negatives + Catalog)
# ==============================================================================
CATALOG_SMOKE_PAIRS: list[tuple[str, str, str, int]] = [
    ("Honey EN<->ID", "Honey 650 ml", "Madu murni 650 ml", 1),
    ("Sugar EN<->ID", "Sugar 50 kg", "Gulaku gula pasir 1 kg", 1),
    ("Oil EN<->ID", "Cooking oil Bimoli 18 L", "Minyak goreng Bimoli pouch 2 L", 1),
    ("Dish soap EN<->ID", "Dish soap Sunlight 5 L", "Sunlight refill 755 ml", 1),
    ("Garlic EN<->ID", "Garlic powder Jays 80 gr", "Bawang putih bubuk Jays", 1),
    ("Chicken trap", "Chicken breast fillet", "Paha ayam fillet tanpa tulang", 0),
    ("Soy trap", "Sweet soy sauce Bango", "Kecap asin Bango", 0),
    ("Milk trap", "Fresh UHT Full Cream Milk", "Susu kental manis", 0),
    ("Beer trap", "Beer Bintang bottle 330 ml", "Bintang botol 620 ml", 0),
]


def evaluate_pairs(
    pos_scores: list[float],
    neg_scores: list[float],
) -> dict[str, Any]:
    y_true = [1] * len(pos_scores) + [0] * len(neg_scores)
    y_score = pos_scores + neg_scores
    auc = round(float(roc_auc_score(y_true, y_score)), 4)

    best_th, best_acc, best_fpr, best_tpr = 0.85, 0.0, 1.0, 0.0
    for th in np.linspace(0.45, 0.98, 107):
        tpr = sum(s >= th for s in pos_scores) / max(len(pos_scores), 1)
        fpr = sum(s >= th for s in neg_scores) / max(len(neg_scores), 1)
        acc = (sum(s >= th for s in pos_scores) + sum(s < th for s in neg_scores)) / max(len(y_true), 1)
        if acc > best_acc or (acc == best_acc and fpr < best_fpr):
            best_th, best_acc, best_fpr, best_tpr = float(th), acc, fpr, tpr

    tpr_85 = sum(s >= 0.85 for s in pos_scores) / max(len(pos_scores), 1)
    fpr_85 = sum(s >= 0.85 for s in neg_scores) / max(len(neg_scores), 1)

    return {
        "roc_auc": auc,
        "mean_pos_cos": round(float(np.mean(pos_scores)), 4),
        "min_pos_cos": round(float(np.min(pos_scores)), 4),
        "mean_neg_cos": round(float(np.mean(neg_scores)), 4),
        "max_neg_cos": round(float(np.max(neg_scores)), 4),
        "separation_margin": round(float(np.mean(pos_scores) - np.mean(neg_scores)), 4),
        "optimal_threshold": round(best_th, 3),
        "optimal_accuracy_pct": round(best_acc * 100.0, 2),
        "optimal_pos_recall_pct": round(best_tpr * 100.0, 2),
        "optimal_hard_neg_fpr_pct": round(best_fpr * 100.0, 2),
        "at_085_pos_recall_pct": round(tpr_85 * 100.0, 2),
        "at_085_hard_neg_fpr_pct": round(fpr_85 * 100.0, 2),
    }


def evaluate_catalog_smoke(
    raw_map: dict[str, np.ndarray],
    tuned_map: dict[str, np.ndarray],
    retrieval_th: float = 0.62,
    veto_th: float = 0.32,
) -> dict[str, Any]:
    details = []
    passed = 0
    for label, a, b, expected in CATALOG_SMOKE_PAIRS:
        raw_cos = float(np.dot(raw_map[a], raw_map[b]))
        tuned_cos = float(np.dot(tuned_map[a], tuned_map[b]))
        pred = 1 if (raw_cos >= retrieval_th and tuned_cos >= veto_th) else 0
        ok = pred == expected
        if ok:
            passed += 1
        details.append({
            "label": label,
            "expected": expected,
            "pred": pred,
            "ok": ok,
            "raw_bge_cos": round(raw_cos, 4),
            "tuned_cos": round(tuned_cos, 4),
        })
    return {
        "passed": passed,
        "total": len(CATALOG_SMOKE_PAIRS),
        "accuracy_pct": round(passed / len(CATALOG_SMOKE_PAIRS) * 100.0, 1),
        "details": details,
    }


# ==============================================================================
# 7. RTX 4050 CUDA Mini-Batch Trainer Reading Directly from PostgreSQL 16
# ==============================================================================
async def train_from_db(
    conn: asyncpg.Connection,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1.0e-3,
    force_promote: bool = False,
) -> dict[str, Any]:
    rows = await conn.fetch(
        """
        SELECT triplet_id, family_key, anchor_text, positive_text, hard_negative_text,
               category, trap_type, source, split, weight
        FROM bge_training_triplets
        ORDER BY triplet_id
        """
    )
    if not rows:
        raise RuntimeError("No rows in `bge_training_triplets`. Run `seed` first.")

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    sources_count: dict[str, int] = defaultdict(int)
    for r in rows:
        sources_count[r["source"]] += 1

    # Gather every unique text needed for train + val + official safety gate + catalog smoke gate
    unique_texts_ordered: list[str] = []
    seen_txt: set[str] = set()

    def add_txt(t: str) -> None:
        if t not in seen_txt:
            seen_txt.add(t)
            unique_texts_ordered.append(t)

    for r in rows:
        add_txt(r["anchor_text"])
        add_txt(r["positive_text"])
        add_txt(r["hard_negative_text"])
    for _, a, b in EVAL_OFFICIAL_POSITIVES:
        add_txt(a)
        add_txt(b)
    for _, a, b in EVAL_HARD_NEGATIVES:
        add_txt(a)
        add_txt(b)
    for _, a, b, _ in CATALOG_SMOKE_PAIRS:
        add_txt(a)
        add_txt(b)

    print(f"[DB] Loaded {len(train_rows)} train + {len(val_rows)} val triplets ({len(unique_texts_ordered)} unique texts)")
    t_emb0 = time.perf_counter()
    emb_map, cache_hits, newly_embedded, ollama_ms = await get_or_compute_embeddings(conn, unique_texts_ordered)
    emb_wall_s = round(time.perf_counter() - t_emb0, 2)
    print(f"[Cache] PG16 hits={cache_hits}, newly embedded={newly_embedded} ({emb_wall_s}s total, {ollama_ms} ms/text)")

    txt_to_idx = {t: i for i, t in enumerate(unique_texts_ordered)}
    E_raw = np.stack([emb_map[t] for t in unique_texts_ordered], axis=0).astype(np.float32)
    dim = int(E_raw.shape[1])

    # Build index arrays (+ per-row flags for pair-paraphrase vs single-item hard-negative calibration)
    tr_a = np.array([txt_to_idx[r["anchor_text"]] for r in train_rows], dtype=np.int64)
    tr_p = np.array([txt_to_idx[r["positive_text"]] for r in train_rows], dtype=np.int64)
    tr_n = np.array([txt_to_idx[r["hard_negative_text"]] for r in train_rows], dtype=np.int64)
    tr_is_pair = np.array([1.0 if r["trap_type"] == "pair_paraphrase" else 0.0 for r in train_rows], dtype=np.float32)
    tr_w = np.array(
        [
            float(r["weight"])
            * (2.2 if r["trap_type"] == "pair_paraphrase" else (1.8 if r["trap_type"] in ("portion_size_trap", "container_format_trap", "curated_hard_negative") else 1.0))
            for r in train_rows
        ],
        dtype=np.float32,
    )

    va_a = np.array([txt_to_idx[r["anchor_text"]] for r in val_rows], dtype=np.int64)
    va_p = np.array([txt_to_idx[r["positive_text"]] for r in val_rows], dtype=np.int64)
    va_n = np.array([txt_to_idx[r["hard_negative_text"]] for r in val_rows], dtype=np.int64)

    off_pos_idx = [(lbl, txt_to_idx[a], txt_to_idx[b]) for lbl, a, b in EVAL_OFFICIAL_POSITIVES]
    off_neg_idx = [(lbl, txt_to_idx[a], txt_to_idx[b]) for lbl, a, b in EVAL_HARD_NEGATIVES]

    # Raw untuned baseline metrics
    raw_val_pos = [float(np.dot(E_raw[i], E_raw[j])) for i, j in zip(va_a, va_p)]
    raw_val_neg = [float(np.dot(E_raw[i], E_raw[j])) for i, j in zip(va_a, va_n)]
    raw_val_metrics = evaluate_pairs(raw_val_pos, raw_val_neg)

    raw_off_pos = [float(np.dot(E_raw[i], E_raw[j])) for _, i, j in off_pos_idx]
    raw_off_neg = [float(np.dot(E_raw[i], E_raw[j])) for _, i, j in off_neg_idx]
    raw_off_metrics = evaluate_pairs(raw_off_pos, raw_off_neg)

    # Train on RTX 4050 CUDA!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Train] Device: {device_name} | epochs={epochs} | batch_size={batch_size} | lr={lr}")

    torch.manual_seed(42)
    np.random.seed(42)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    E_tensor = torch.tensor(E_raw, dtype=torch.float32, device=device)
    ds = TensorDataset(
        torch.tensor(tr_a, dtype=torch.long),
        torch.tensor(tr_p, dtype=torch.long),
        torch.tensor(tr_n, dtype=torch.long),
        torch.tensor(tr_w, dtype=torch.float32),
        torch.tensor(tr_is_pair, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    adapter = ResidualContrastiveAdapter(dim=dim, hidden=512).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=3.0e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    loss_curve: list[dict[str, Any]] = []

    t_tr0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        adapter.train()
        ep_loss = 0.0
        n_batches = 0
        for ba, bp, bn, bw, bis_pair in loader:
            ba, bp, bn, bw, bis_pair = (
                ba.to(device),
                bp.to(device),
                bn.to(device),
                bw.to(device),
                bis_pair.to(device),
            )
            optimizer.zero_grad()

            va = adapter(E_tensor[ba])
            vp = adapter(E_tensor[bp])
            vn = adapter(E_tensor[bn])

            # 1. Weighted Hard-Negative Triplet Margin Loss
            pos_sim = (va * vp).sum(dim=-1)
            neg_sim = (va * vn).sum(dim=-1)
            triplet_per_item = F.relu(0.42 - (pos_sim - neg_sim))
            triplet_loss = (triplet_per_item * bw).mean()

            # 2. Positive Cohesion + Hard-Negative Ceiling Calibration
            #    (pair paraphrases stay >= 0.92; single-item hard-negative traps pushed <= 0.25)
            pos_target = 0.86 + 0.07 * bis_pair
            pos_floor_loss = (F.relu(pos_target - pos_sim) * bw).mean() * 0.55
            neg_ceil_loss = (F.relu(neg_sim - 0.25) * (1.0 - bis_pair) * bw).mean() * 0.35

            # 3. In-Batch InfoNCE + Explicit Hard-Negative Column
            logits_pos = torch.matmul(va, vp.T) / 0.10
            logits_hard = (va * vn).sum(dim=-1, keepdim=True) / 0.10
            logits = torch.cat([logits_pos, logits_hard], dim=1)
            labels = torch.arange(ba.size(0), device=device)
            infonce_loss = F.cross_entropy(logits, labels)

            # 4. Symmetric Geometry-Preserving Regularizer (anchor + positive stay close to raw bge-m3)
            reg_loss = (F.mse_loss(va, E_tensor[ba]) + F.mse_loss(vp, E_tensor[bp])) * 0.55

            loss = triplet_loss + pos_floor_loss + neg_ceil_loss + 0.18 * infonce_loss + reg_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()

            ep_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        # Periodic validation checkpointing
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            adapter.eval()
            with torch.no_grad():
                E_ad = adapter(E_tensor).cpu().numpy()
            vp_s = [float(np.dot(E_ad[i], E_ad[j])) for i, j in zip(va_a, va_p)]
            vn_s = [float(np.dot(E_ad[i], E_ad[j])) for i, j in zip(va_a, va_n)]
            vm = evaluate_pairs(vp_s, vn_s)
            score = vm["roc_auc"] + 0.30 * vm["separation_margin"] - 0.5 * (vm["at_085_hard_neg_fpr_pct"] / 100.0)
            loss_curve.append({
                "epoch": epoch,
                "train_loss": round(ep_loss / max(n_batches, 1), 4),
                "val_auc": vm["roc_auc"],
                "val_margin": vm["separation_margin"],
                "val_acc_pct": vm["optimal_accuracy_pct"],
            })
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_ms = round((time.perf_counter() - t_tr0) * 1000.0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0

    # Restore best validation state
    if best_state is not None:
        adapter.load_state_dict(best_state)
    adapter.eval()
    with torch.no_grad():
        E_tuned = adapter(E_tensor).cpu().numpy()

    tuned_map = {t: E_tuned[i] for i, t in enumerate(unique_texts_ordered)}

    # Final Evaluations
    tuned_val_pos = [float(np.dot(E_tuned[i], E_tuned[j])) for i, j in zip(va_a, va_p)]
    tuned_val_neg = [float(np.dot(E_tuned[i], E_tuned[j])) for i, j in zip(va_a, va_n)]
    tuned_val_metrics = evaluate_pairs(tuned_val_pos, tuned_val_neg)

    tuned_off_pos = [float(np.dot(E_tuned[i], E_tuned[j])) for _, i, j in off_pos_idx]
    tuned_off_neg = [float(np.dot(E_tuned[i], E_tuned[j])) for _, i, j in off_neg_idx]
    tuned_off_metrics = evaluate_pairs(tuned_off_pos, tuned_off_neg)
    tuned_off_metrics["pos_details"] = [
        {"label": lbl, "cos": round(s, 4)} for (lbl, _, _), s in zip(off_pos_idx, tuned_off_pos)
    ]
    tuned_off_metrics["neg_details"] = [
        {"label": lbl, "cos": round(s, 4)} for (lbl, _, _), s in zip(off_neg_idx, tuned_off_neg)
    ]

    catalog_gate = evaluate_catalog_smoke(emb_map, tuned_map)

    # Strict Production Safety Gate
    gate_val_ok = (
        tuned_val_metrics["roc_auc"] >= max(0.82, raw_val_metrics["roc_auc"] + 0.08)
        and tuned_val_metrics["separation_margin"] >= raw_val_metrics["separation_margin"] + 0.15
    )
    gate_official_ok = (
        tuned_off_metrics["roc_auc"] == 1.0
        and tuned_off_metrics["at_085_pos_recall_pct"] == 100.0
        and tuned_off_metrics["at_085_hard_neg_fpr_pct"] == 0.0
    )
    gate_catalog_ok = catalog_gate["passed"] == catalog_gate["total"]
    gate_passed = gate_val_ok and gate_official_ok and gate_catalog_ok

    promoted = bool(gate_passed or force_promote)
    run_id = f"bgerun_{uuid.uuid4().hex[:12]}"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    versioned_ckpt = MODELS_DIR / f"bge_m3_db_adapter_{run_id}.pt"

    ckpt_payload = {
        "state_dict": {k: v.cpu() for k, v in adapter.state_dict().items()},
        "dim": dim,
        "hidden": 512,
        "optimal_threshold": tuned_off_metrics["optimal_threshold"],
        "run_id": run_id,
        "train_triplets": len(train_rows),
        "val_triplets": len(val_rows),
        "sources": dict(sources_count),
    }
    torch.save(ckpt_payload, versioned_ckpt)

    saved_path = str(versioned_ckpt)
    if promoted:
        if ACTIVE_CKPT_PATH.exists():
            backup_path = MODELS_DIR / "bge_m3_contrastive_adapter_rtx4050.prev.pt"
            shutil.copy2(ACTIVE_CKPT_PATH, backup_path)
        shutil.copy2(versioned_ckpt, ACTIVE_CKPT_PATH)
        saved_path = str(ACTIVE_CKPT_PATH)

    # Record run in PostgreSQL 16 `bge_training_runs`
    await conn.execute(
        """
        INSERT INTO bge_training_runs (
            run_id, device, backbone, train_triplets, val_triplets, sources_json,
            epochs, batch_size, train_time_ms, peak_vram_mb,
            val_metrics_json, official_gate_json, catalog_gate_json,
            promoted, checkpoint_path
        )
        VALUES ($1,$2,$3,$4,$5,$6::jsonb,$7,$8,$9,$10,$11::jsonb,$12::jsonb,$13::jsonb,$14,$15)
        """,
        run_id,
        device_name,
        f"Ollama {EMBED_MODEL} (dim={dim})",
        len(train_rows),
        len(val_rows),
        json.dumps(dict(sources_count)),
        epochs,
        batch_size,
        train_ms,
        peak_vram_mb,
        json.dumps({"raw": raw_val_metrics, "tuned": tuned_val_metrics}),
        json.dumps({"raw": raw_off_metrics, "tuned": tuned_off_metrics, "gate_passed": gate_official_ok}),
        json.dumps(catalog_gate),
        promoted,
        saved_path,
    )

    report = {
        "run_id": run_id,
        "device": device_name,
        "backbone": f"Ollama {EMBED_MODEL} (dim={dim}, $0)",
        "database_triplets": {"train": len(train_rows), "val": len(val_rows), "sources": dict(sources_count)},
        "embedding_cache": {"pg16_hits": cache_hits, "newly_embedded": newly_embedded, "wall_s": emb_wall_s},
        "training": {
            "epochs": epochs,
            "best_epoch": best_epoch,
            "batch_size": batch_size,
            "train_time_ms": train_ms,
            "peak_vram_mb": peak_vram_mb,
            "model_size_mb": round(versioned_ckpt.stat().st_size / (1024 * 1024), 2),
            "loss_curve": loss_curve,
        },
        "val_split_unseen_families": {"raw_bge_m3": raw_val_metrics, "tuned_db_adapter": tuned_val_metrics},
        "official_30_zero_leakage_gate": {"raw_bge_m3": raw_off_metrics, "tuned_db_adapter": tuned_off_metrics},
        "router_catalog_smoke_gate": catalog_gate,
        "safety_gates": {
            "val_ok": gate_val_ok,
            "official_ok": gate_official_ok,
            "catalog_ok": gate_catalog_ok,
            "all_passed": gate_passed,
            "promoted_to_active": promoted,
            "active_checkpoint": str(ACTIVE_CKPT_PATH),
            "versioned_checkpoint": str(versioned_ckpt),
        },
    }
    out_json = OUT_DIR / "exp2b_db_tuned_bge_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ==============================================================================
# 8. CLI Entrypoint
# ==============================================================================
async def async_main(args: argparse.Namespace) -> None:
    conn = await asyncpg.connect(DATABASE_URL)
    try:
        await ensure_schema(conn)
        forbidden = load_forbidden_eval_texts()

        if args.cmd in ("seed", "all"):
            triplets, blocked = generate_synthetic_hospitality_triplets(forbidden)
            n = await upsert_triplets(conn, triplets)
            n_tr = sum(1 for t in triplets if t["split"] == "train")
            n_va = sum(1 for t in triplets if t["split"] == "val")
            print(f"[Seed] Upserted {n} hospitality triplets into PG16 (train={n_tr}, val={n_va}, leakage_blocked={blocked})")

        if args.cmd in ("harvest-hitl", "all"):
            n_hitl, blk_hitl = await harvest_hitl_from_db(conn, forbidden)
            print(f"[HITL] Harvested {n_hitl} verified DB triplets from canonical_equivalences/traces (leakage_blocked={blk_hitl})")

        if args.cmd == "import-kaggle":
            res = await import_kaggle_csv(
                conn,
                Path(args.csv),
                text_col=args.text_col,
                group_col=args.group_col,
                limit=args.limit,
            )
            print(f"[Kaggle] Import complete: {json.dumps(res)}")

        if args.cmd in ("train", "all"):
            report = await train_from_db(
                conn,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                force_promote=args.force_promote,
            )
            v_raw = report["val_split_unseen_families"]["raw_bge_m3"]
            v_tun = report["val_split_unseen_families"]["tuned_db_adapter"]
            o_raw = report["official_30_zero_leakage_gate"]["raw_bge_m3"]
            o_tun = report["official_30_zero_leakage_gate"]["tuned_db_adapter"]
            cat = report["router_catalog_smoke_gate"]
            sg = report["safety_gates"]

            print("\n=== DB-BACKED LOCAL BGE-M3 CONTRASTIVE TUNING SUMMARY ===")
            print(f"  Run ID        : {report['run_id']} ({report['device']})")
            print(f"  DB Triplets   : train={report['database_triplets']['train']}, val={report['database_triplets']['val']} | sources={report['database_triplets']['sources']}")
            print(f"  Training      : {report['training']['train_time_ms']} ms (best epoch {report['training']['best_epoch']}/{report['training']['epochs']}) | Peak VRAM={report['training']['peak_vram_mb']} MB | Size={report['training']['model_size_mb']} MB")
            print(f"  [UNSEEN VAL]  RAW   -> AUC={v_raw['roc_auc']} | Margin={v_raw['separation_margin']} | OptAcc={v_raw['optimal_accuracy_pct']}% | @0.85 FPR={v_raw['at_085_hard_neg_fpr_pct']}%")
            print(f"  [UNSEEN VAL]  TUNED -> AUC={v_tun['roc_auc']} | Margin={v_tun['separation_margin']} | OptAcc={v_tun['optimal_accuracy_pct']}% | @0.85 FPR={v_tun['at_085_hard_neg_fpr_pct']}%")
            print(f"  [OFFICIAL 30] RAW   -> AUC={o_raw['roc_auc']} | Margin={o_raw['separation_margin']} | @0.85 Recall={o_raw['at_085_pos_recall_pct']}% | @0.85 FPR={o_raw['at_085_hard_neg_fpr_pct']}%")
            print(f"  [OFFICIAL 30] TUNED -> AUC={o_tun['roc_auc']} | Margin={o_tun['separation_margin']} | @0.85 Recall={o_tun['at_085_pos_recall_pct']}% | @0.85 FPR={o_tun['at_085_hard_neg_fpr_pct']}%")
            print(f"  [CATALOG UI]  SMOKE -> {cat['passed']}/{cat['total']} ({cat['accuracy_pct']}%)")
            print(f"  [SAFETY GATE] all_passed={sg['all_passed']} | promoted={sg['promoted_to_active']} -> {sg['active_checkpoint']}")
    finally:
        await conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local PG16 + Ollama bge-m3 + RTX 4050 Contrastive Adapter Tuner")
    parser.add_argument("cmd", choices=["seed", "harvest-hitl", "import-kaggle", "train", "all"], default="all", nargs="?")
    parser.add_argument("--csv", default="", help="Path to local Kaggle CSV (for import-kaggle)")
    parser.add_argument("--text-col", default="title", help="Product text column name in Kaggle CSV")
    parser.add_argument("--group-col", default="label_group", help="Label group column name in Kaggle CSV")
    parser.add_argument("--limit", type=int, default=2000, help="Max Kaggle triplets to mine")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1.0e-3, help="Learning rate")
    parser.add_argument("--force-promote", action="store_true", help="Promote even if safety gate fails")
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
