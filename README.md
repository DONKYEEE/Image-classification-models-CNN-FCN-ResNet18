# Przetwarzanie obrazów i widzenie komputerowe – Projekt 2

Klasyfikacja obrazów ze zbioru **CIFAR-10** (32×32 px, 10 klas) przy użyciu trzech architektur sieci neuronowych w PyTorch:
1. **CNN** – klasyczna sieć konwolucyjna (`models/CNN.py`)
2. **FCN** – sieć w pełni konwolucyjna (`models/FCN.py`)
3. **Mini-ResNet** – sieć rezydualna (`models/Mini-ResNet.py`)

## Struktura projektu

- `models/` – definicje 3 architektur sieci neuronowych (`CNN.py`, `FCN.py`, `Mini-ResNet.py`)
- `src/` – wspólna konfiguracja, ładowanie i podział danych, pętla treningowa, metryki (`numpy`) i predykcja nowych zdjęć
- `main.py` – główny program konsolowy (CLI)
- `data/` – zbiór CIFAR-10 (ignorowany przez Git)
- `model_save/` – zapisane wagi wytrenowanych modeli (ignorowane przez Git)
- `results/` – logi treningu, macierze pomyłek i wykresy do sprawozdania
- `test_images/` – przykładowe zdjęcia do testowania klasyfikacji
- `report/` – materiały i sprawozdanie końcowe

## Uruchomienie

Aktywacja środowiska wirtualnego w VS Code (PowerShell):
```powershell
.venv\Scripts\Activate.ps1
```

Zapis zmian w Git:
```powershell
git add .
git commit -m "Opis zmian"
```
