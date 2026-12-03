"""
Configuration for the VOCX AI Category Classification Module.
Defines canonical categories, dataset paths, mappings, and reproducibility settings.
"""

from pathlib import Path

RANDOM_SEED = 42

# Five required primary categories
CATEGORIES = ["Payment", "Delivery", "Refund", "Technical", "Login"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(CATEGORIES)}
ID_TO_LABEL = {idx: label for idx, label in enumerate(CATEGORIES)}

# Directory paths (relative to this config file, configurable via environment if needed)
MODULE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = MODULE_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EDA_OUTPUT_DIR = MODULE_ROOT / "eda" / "outputs"
ARTIFACTS_DIR = MODULE_ROOT / "artifacts"
BASELINE_DIR = ARTIFACTS_DIR / "baseline"
DISTILBERT_DIR = ARTIFACTS_DIR / "distilbert"
FINAL_MODEL_DIR = ARTIFACTS_DIR / "final"

# Raw dataset filenames
BITEXT_RAW_FILE = RAW_DATA_DIR / "bitext-retail-ecommerce-llm-chatbot-training-dataset.csv"
BANKING77_RAW_FILE = RAW_DATA_DIR / "banking77_train.jsonl"
TOBI_TICKETS_RAW_FILE = RAW_DATA_DIR / "tobi_tickets_en_4_20k.csv"

# Bitext Retail/E-commerce intent -> 5-class mapping
BITEXT_INTENT_MAP = {
    # Payment
    "pay": "Payment",
    "payment_issue": "Payment",
    "payment_methods": "Payment",
    # Delivery
    "damaged_delivery": "Delivery",
    "delivery_issue": "Delivery",
    "delivery_time": "Delivery",
    "missing_item": "Delivery",
    "shipping_costs": "Delivery",
    "track_delivery": "Delivery",
    "wrong_item": "Delivery",
    # Refund
    "refund_policy": "Refund",
    "refund_status": "Refund",
    "request_refund": "Refund",
    "return_policy": "Refund",
    "return_product": "Refund",
    "return_product_in_store": "Refund",
    "return_product_online": "Refund",
    # Technical
    "technical_issue": "Technical",
    "use_app": "Technical",
    # Login / Account Access
    "recover_password": "Login",
    "open_account": "Login",
    "change_account": "Login",
}

# Supplementary Dataset 1: mteb/banking77 intent -> 5-class mapping
# Selected strictly for consumer-style coverage of double-charge/card payment failures,
# refund delays, card delivery arrival, and passcode/login lockouts.
BANKING77_INTENT_MAP = {
    # Payment
    "transaction_charged_twice": "Payment",
    "declined_card_payment": "Payment",
    "card_payment_fee_charged": "Payment",
    "failed_transfer": "Payment",
    "top_up_failed": "Payment",
    "extra_charge_on_statement": "Payment",
    "card_not_working": "Payment",
    # Refund
    "request_refund": "Refund",
    "Refund_not_showing_up": "Refund",
    "reverted_card_payment?": "Refund",
    # Delivery
    "card_arrival": "Delivery",
    "card_delivery_estimate": "Delivery",
    # Login
    "passcode_forgotten": "Login",
    "pin_blocked": "Login",
    "unable_to_verify_identity": "Login",
}
