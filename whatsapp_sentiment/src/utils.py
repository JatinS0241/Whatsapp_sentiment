import re
import pandas as pd
from pathlib import Path

WHATSAPP_PATTERN = r"(\d{1,2}/\d{1,2}/\d{2,4}), (\d{1,2}:\d{2}) - (.*?): (.*)"

def parse_whatsapp_chat(file_path: str) -> pd.DataFrame:
    """Parse a WhatsApp exported .txt file into a DataFrame.

    Columns: timestamp (string), sender, message
    """
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"Chat file not found: {file_path}")

    with p.open(encoding='utf-8') as f:
        lines = f.readlines()

    data = []
    for line in lines:
        match = re.match(WHATSAPP_PATTERN, line)
        if match:
            date, time, sender, msg = match.groups()
            data.append([f"{date} {time}", sender, msg.strip()])
    df = pd.DataFrame(data, columns=["timestamp", "sender", "message"])
    return df
