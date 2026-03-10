import sys
import yaml
import os
import datetime

from yolo_pipeline import CrowdMonitor
from csr_pipeline import run_inference as run_csr_engine


def setup_folders():
    """Ensure report folder exists."""
    folder = "csv_reports"

    if not os.path.exists(folder):
        os.makedirs(folder)
        print(f"[SYSTEM] Created directory: {folder}")

    return folder


def get_report_path(prefix="report"):
    """Create timestamped report file."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join("csv_reports", f"{prefix}_{timestamp}.csv")


def load_config():
    """Load YAML config safely."""
    try:
        with open("config.yaml", "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print("[ERROR] config.yaml not found.")
        sys.exit(1)


def run_yolo_mode():

    print("\n[YOLO MODE] Live Crowd Monitoring")

    camera_input = input("Camera source (default 0): ").strip()

    if camera_input == "":
        camera_input = 0
    elif camera_input.isdigit():
        camera_input = int(camera_input)

    roi_choice = input("Enable ROI selection? (y/n): ").lower()

    use_roi = roi_choice == "y"

    session_csv = get_report_path("yolo_live")

    monitor = CrowdMonitor(
        source=camera_input,
        use_roi=use_roi
    )

    print(f"[INFO] Live session data will be indexed in csv_reports/")
    monitor.start()


def run_csr_mode(cfg):

    print("\n[CSR MODE] Image / Video Crowd Counting")

    path = input("Enter file path: ").strip().replace('"', '')

    if not os.path.exists(path):
        print("[ERROR] File not found.")
        return

    cfg["inference"]["source"] = path

    report_path = get_report_path("csr_static")

    cfg["evaluation"]["report_path"] = report_path

    print(f"[INFO] Results will be saved to: {report_path}")

    run_csr_engine(cfg)


def main():

    setup_folders()

    cfg = load_config()

    print("\n" + "=" * 55)
    print("         CROWD ANALYTICS HYBRID SYSTEM")
    print("=" * 55)
    print("1 → LIVE WEBCAM MODE (YOLO + Tracking)")
    print("2 → IMAGE / VIDEO FILE (CSR Density)")
    print("=" * 55)

    choice = input("Select option: ").strip()

    if choice == "1":
        run_yolo_mode()

    elif choice == "2":
        run_csr_mode(cfg)

    else:
        print("[INVALID] Please choose 1 or 2.")


if __name__ == "__main__":
    main()