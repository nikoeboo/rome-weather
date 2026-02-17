Analyse

- Am schwierigsten zu unterscheidende Klassen:
Im Basisdatensatz war das am schwierigsten zu unterscheidende Paar „Nebelig“ vs. „Regnerisch“.

Nach Anwendung der Datenerweiterung verlagerte sich die Hauptschwierigkeit des Modells leicht auf „Bewölkt“ vs. „Regnerisch“.

- Überanpassung/Unteranpassung:
Keines der Modelle zeigt deutliche Anzeichen von Unteranpassung. Der Trainingsverlust sank über die Epochen hinweg stetig, was insbesondere angesichts der geringen Datensatzgröße auf eine leichte Überanpassung hindeuten könnte.

- Nächster Schritt zur Verbesserung der Genauigkeit: Implementieren Sie die Datenerweiterung durch Anwendung randomisierter geometrischer und Farbtransformationen, um die Diversität des Datensatzes zu erhöhen.


* Kurze Beschreibung der Lösung

In dieser Aufgabe wurde ein neuronales Netz zur Klassifikation von Wetterbildern implementiert und trainiert.

Das Training, die Validierung und die Evaluation erfolgen innerhalb eines einzigen Skripts (train.py).
Nach dem Training wird das Modell direkt auf einem separaten Validierungs-/Test-Split ausgewertet. Dabei werden Kennzahlen wie Loss, Accuracy, F1-Score und Confusion Matrix berechnet.

Zusätzlich wurde ein zweites Modell mit Data Augmentation trainiert, um die Generalisierungsfähigkeit zu verbessern. Die Metriken beider Modelle werden gemeinsam in einer JSON-Datei gespeichert und verglichen.


* Installations- und Ausführungsanleitung
Voraussetzungen
Python ≥ 3.9
Virtuelle Umgebung (empfohlen)

Installation
python -m venv venv
source venv/bin/activate

pip install -r torch torchvision numpy scikit-learn

Ausführung
python train.py


* Hardware 
CPU