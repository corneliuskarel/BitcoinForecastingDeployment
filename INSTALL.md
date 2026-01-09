# Installation Guide
## Cara Install Library dari pg.py

### Windows:
```bash
# Option 1: Gunakan script batch
install_requirements.bat

# Option 2: Manual install
pip install -r requirements.txt

# Option 3: Jika pip tidak ditemukan
python -m pip install -r requirements.txt
# atau
py -m pip install -r requirements.txt
```

### Linux/Mac:
```bash
# Option 1: Gunakan script shell
chmod +x install_requirements.sh
./install_requirements.sh

# Option 2: Manual install
pip install -r requirements.txt
# atau
python3 -m pip install -r requirements.txt
```

### Library yang Diinstall:
- **matplotlib** - untuk plotting di pg.py
- **seaborn** - untuk visualization di pg.py
- **torch** - untuk LSTM model
- **statsmodels** - untuk ARIMAX/SARIMAX
- **scikit-learn** - untuk preprocessing
- **tqdm** - untuk progress bars
- **streamlit** - untuk dashboard
- **plotly** - untuk interactive charts
- **yfinance** - untuk data fetching
- **pandas, numpy** - untuk data processing
- **joblib** - untuk model saving/loading
- **openpyxl** - untuk Excel export

### Verifikasi Install:
```bash
pip list | findstr -i "matplotlib seaborn torch statsmodels"
```

