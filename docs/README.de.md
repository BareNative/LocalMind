<div align="center">

# LocalMind

**Mistral 5 und andere große Sprachmodelle lokal ausführen, auf jeder Hardware.**

Lokale Mistral-5-Inferenz-Engine in C++23 · GPU über Vulkan · OpenAI-kompatible API · ohne Python

[![CI](https://github.com/BareNative/LocalMind/actions/workflows/ci.yml/badge.svg)](https://github.com/BareNative/LocalMind/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/BareNative/LocalMind)](https://github.com/BareNative/LocalMind/releases)
[![Lizenz](https://img.shields.io/badge/licence-EUPL--1.2%20OR%20commercial-blue)](../LICENSE)

[English](../README.md) · [Français](README.fr.md) · **Deutsch** · [Español](README.es.md)

</div>

LocalMind ist eine quelloffene Engine samt Oberfläche für **lokale LLM-Inferenz** mit dem Ziel, **auf jeder Hardware zu laufen**:
mit großer, kleiner oder ganz ohne Grafikkarte. Ein Modell muss nicht in die Grafikkarte passen: LocalMind misst, was die Maschine tatsächlich leistet (Durchsatz von
Speicher, PCIe und SSD), verteilt die Gewichte anhand dieser Messungen auf VRAM, RAM und SSD und zeigt alles live.

Hauptziel ist **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`: 95 Milliarden Parameter, davon 6,7 Milliarden
je Token aktiv, 59 GiB). Es ist ein Mixture-of-Experts-Modell, bei dem jedes Token nur 280 der 14.336 Experten liest; erst
das macht drei Speicherebenen praktikabel. Auch die dichten Mistral-Modelle (7B v0.3, Nemo, Small, Ministral, Ministral 3) und Mistral Small 4 laufen damit.

Geschrieben in C++23 (Module), mit [WebFront](https://github.com/ambroise-leclerc/WebFront) für die Oberfläche und
[cppmcache](https://github.com/ambroise-leclerc/cppmcache) als Compiler-Cache.

## Warum LocalMind

- **Modelle, die größer sind als Ihr VRAM**: drei Speicherebenen, die meistgenutzten Experten nahe an der Rechnung.
- **Gemessene Platzierung**: Der Plan geht vom Durchsatz Ihrer Maschine aus, nicht vom Datenblatt.
- **Mistral 5 zuerst**: Mistral 5 Nano, ein Mixture-of-Experts-Modell mit 95 Milliarden Parametern, ist das Hauptziel.
- **Heute Vulkan, bald weitere Backends**: ROCm, CUDA und andere sind der nächste Schritt; ohne GPU übernimmt die CPU-Engine.
- **Sofort anschließbare API**: OpenAI-kompatibel, mit Streaming, getrenntem Gedankengang und Funktionsaufrufen.
- **Ihre Daten bleiben bei Ihnen**: Die Inferenz läuft auf Ihrem Rechner; das Modell wird einmal von Hugging Face geladen.
- **Sie sehen, was passiert**: Hardware, Platzierung, Engine und Anfragen live.
- **Gegen Referenzen geprüft**: Tokenizer gegen `mistral-common`, dichte Modelle gegen `transformers`.

## Rundgang

Die Oberfläche ist derzeit auf Französisch.

**Der Benchmark-Modus**: Ohne Optionen geöffnet, zeigt LocalMind, was die Maschine leistet. Es probiert seine Optimierungen nacheinander aus, vergibt eine Punktzahl und ordnet die besten Konfigurationen zur Auswahl. Was die Antworten weniger originalgetreu macht, wird getrennt gemessen, nennt den Anteil der geänderten Tokens und schaltet sich nie von selbst ein. Danach schlägt es die Modelle und Quantisierungen vor, die zur Maschine passen.

![Benchmark-Modus: die gezeichnete Maschine, die geprüfte Optimierung gegen die aktuelle und die vorläufige Rangliste (Beispielwerte)](images/benchmark.png)

**Die Maschine**: Komponenten, Busse und gemessener Durchsatz, live aktualisiert.

![Maschinenansicht: SSD, Prozessor, Speicher und GPU mit ihren Bussen und gemessenem Durchsatz](images/machine.png)

**Die Platzierung**: woraus ein Modell besteht und wohin jeder Teil käme.

![Modellblatt: Zusammensetzung der Gewichte und Verteilung auf VRAM, RAM und SSD](images/models.png)

**Das Gespräch**: die Antwort, die Zeit je Modellteil und der Experten-Cache.

![Gespräch mit Mistral 5 Nano neben den Kennzahlen der Engine](images/chat.png)

**Live-Verfolgung**: Gedankengang, Zeitachse der Engine und Werkzeugaufrufe, für Anfragen aus der Oberfläche oder der API.

![Bereiche zur Verfolgung einer Anfrage: Gedankengang, Engine und Werkzeuge](images/live.png)

**Im Modell**: auf Wunsch die Experten, die jedes Token durchläuft, wo sie berechnet wurden, und die Stärke jedes Residualstroms entlang der Schichten. Ein zweiter Schalter fügt den latenten Raum hinzu: eine Punktwolke der Tokens aus ihren verborgenen Zuständen und das, was das Modell antworten würde, wenn es nach jeder Schicht anhielte. Er zeigt den Text der Tokens; die Zustände bleiben im Arbeitsspeicher und werden vergessen, wenn die Ansicht geschlossen wird. Jeder dieser Bereiche lässt sich in ein eigenes Fenster verschieben.

## Stand

| Teil | Stand |
| --- | --- |
| Hardware-Inventar, Telemetrie, Durchsatzmessungen (RAM, PCIe, SSD) | funktioniert unter Linux und Windows (unter Windows ohne Prozessortemperatur); unter macOS wurden die Messungen auf einem Apple M2 ausgeführt |
| Hugging Face: Suche, Lesen eines Repositorys ohne Download, fortsetzbare Downloads | funktioniert |
| Platzierungsplaner für VRAM / RAM / SSD | funktioniert; Geschwindigkeiten werden aus dem Durchsatz geschätzt |
| Tekken-Tokenizer (v3 bis v15) und SentencePiece (v3) mit ihren Gesprächsformaten | funktioniert; Token für Token mit `mistral-common` verglichen |
| Mistral-5-Nano-Engine auf der CPU (Referenz) | funktioniert: Text, Gedankengang, FP8-Emulation des Trainings |
| OpenAI-kompatible HTTP-API (Streaming, getrennter Gedankengang, Funktionsaufrufe) | funktioniert lokal; mit dem Python-Client von OpenAI getestet |
| Vulkan-GPU-Engine: Rumpf und Kopf im VRAM, Experten-Cache bei Bedarf gefüllt, fehlende Experten rechnet die CPU | funktioniert auf Radeon (RADV), auf einer GeForce RTX 4060 Ti (Windows) und auf einem Apple M2 mit 16 GB (MoltenVK), dort ohne Experten-Cache; noch nicht auf Intel erprobt |
| HIP-Engine für AMD-Karten, gewählt mit `--device-api hip` ([Messungen](inference/hip.md), auf Französisch) | optional, nur unter Linux, gebaut mit `-DLOCALMIND_HIP=ON`; nur auf einer Radeon AI PRO R9700 erprobt; kehrt mit Angabe des Grundes zu Vulkan zurück, wenn sie nicht laufen kann |
| CUDA-Engine für NVIDIA-Karten, standardmäßig verwendet, wo sie gebaut ist, außer wenn die Karte die Token des Entwurfsmodells prüft; `--device-api vulkan` für Vulkan ([Messungen](inference/cuda.md), auf Französisch) | optional, unter Linux und Windows, gebaut mit `-DLOCALMIND_CUDA=ON`; nur auf einer GeForce RTX 4060 Ti erprobt; kehrt mit Angabe des Grundes zu Vulkan zurück, wenn sie nicht laufen kann |
| Metal-Engine für Apple-Chips, dort der Standard (`--device-api vulkan` für die andere) ([Messungen](inference/metal.md), auf Französisch) | standardmäßig gebaut, ab macOS 15; nur auf einem M2 erprobt; kehrt mit Angabe des Grundes zu Vulkan zurück, wenn sie nicht laufen kann |
| Direct3D-12-Engine für Windows, gewählt mit `--device-api d3d12` ([Messungen](inference/d3d12.md), auf Französisch) | unter Windows standardmäßig gebaut; nur auf einer GeForce RTX 4060 Ti erprobt; kehrt mit Angabe des Grundes zu Vulkan zurück, wenn sie nicht laufen kann |
| Multi-Token-Vorhersage (MTP): drei Entwurfstoken, die der Rumpf prüft | funktioniert; schneller auf der CPU und mit Vulkan auf einer Grafikkarte, die alle Experten im RAM liest; sonst nicht geladen ([ADR 0122](adr/0122-charger-le-drafter-a-cote-d-une-carte-qui-lit-tous-les-experts.md), [ADR 0010](adr/0010-charger-le-drafter-la-ou-il-accelere.md), [ADR 0025](adr/0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md)) |
| SSD-Ebene: Experten, die nicht in den RAM passen, werden per Direktzugriff in eine RAM-Arena gelesen ([ADR 0013](adr/0013-lectures-directes-des-experts.md)) | funktioniert unter Linux, Windows und macOS |
| Nutzungsprofil der Experten, von Sitzung zu Sitzung gespeichert vom Planer und zum Füllen der Experten-Caches beim Laden verwendet ([ADR 0014](adr/0014-profil-d-usage-des-experts.md)) | funktioniert |
| Geroutete Experten eines Blocks werden beim Generieren vor seinem Mixer gestartet ([ADR 0015](adr/0015-experts-lances-avant-le-melangeur.md)) | funktioniert; mit GPU 8 bis 14 % mehr Tokens/s, ohne kein Gewinn |
| Bilder (PNG, JPEG) mit Mistral 5 Nano, in der Oberfläche, der API und mit `--run --image` | funktioniert; bei einem Bild von 1024×768 auf dem Entwicklungsrechner beginnt die Antwort nach etwa 75 s, davon 12 im Bildencoder auf der GPU; auf der CPU braucht allein der Encoder etwa zweieinhalb Minuten |
| Dichte Mistral-Modelle (7B v0.3, Nemo, Small, Ministral) | laufen auf der CPU, die Schichten, die ins VRAM passen, auf der GPU; Logits mit `transformers` verglichen. GGUF-Dateien dieser Modelle (Q8_0, Q6_K, Q4_K, [ADR 0019](adr/0019-lire-les-gguf-des-modeles-denses.md)) laufen ebenfalls, gewählt als `Repository:Quantisierung`; Mistral 7B Instruct v0.3 in Q4_K_M liefert auf CPU und GPU dieselben Wörter. Ministral 3 läuft mit seinen veröffentlichten FP8-Gewichten ([ADR 0087](adr/0087-lire-ministral-3-en-fp8.md)), nur mit Text |
| Mistral Small 4 (119B, 128 Experten pro Schicht) | nur mit Text; an einem kleinen Zufallsmodell mit `transformers` verglichen, danach mit den veröffentlichten Gewichten (121 GB) ausgeführt; Experten, die nicht ins VRAM passen, berechnet die CPU: 2 bis 3,5 Token/s mit 32 GB VRAM und 96 GB RAM ([ADR 0096](adr/0096-mistral-small-4-dans-le-moteur-dense.md), [ADR 0097](adr/0097-suivre-apply-scale-pour-l-attention-latente.md)) |

## Leistung

Gemessen auf dem Entwicklungsrechner (Ryzen 9 3900X, 96 GiB DDR4, Radeon AI PRO R9700 32 GB, Linux, RADV), Mistral 5 Nano,
256 Token bei Temperatur 0 über die API, mit den Standardeinstellungen der Version 0.7 und den Kopiereinheiten der Karte (je drei Läufe, 20 Sekunden nachdem das Modell bereit war):

| Prompt | Erstes Token | Erzeugung (Token/s) |
| --- | --- | --- |
| Prosa, 2.077 Token | 1,1 bis 1,2 s | 94 bis 95 |
| Code, 2.077 Token | 1,2 bis 1,3 s | 101 |
| Prosa, 11.439 Token | 5,3 bis 5,4 s | 102 bis 103 |

Zwei gemeinsam beantwortete Anfragen mit kurzen Prompts ergeben zusammen 125 bis 129 Token/s, vier ergeben 175 bis 182 ([Messungen](adr/0199-repondre-a-plusieurs-demandes-a-la-fois.md), auf Französisch).

Standardmäßig werden einige Matrizen der Karte auf sechs Bit pro Gewicht gerundet, wo die Karte kooperative Matrizen dafür hat oder über CUDA angesteuert wird, und sonst auf ein Byte. Das ändert die Antworten;
`--six-bit-trunk off` behält ein Byte: je nach Text 3 % schneller bis 14 % langsamer, mit Antworten, die etwas näher an denen des Modells liegen ([ADR 0175](adr/0175-arrondir-sur-six-bits-par-defaut.md)).
`--whole-trunk off` stellt die Werte des Modells wieder her, bei 59 bis 68 Token/s mit Version 0.4 ([ADR 0152](adr/0152-arrondir-par-defaut-les-matrices-bf16-de-la-carte.md)).
Die CPU allein (12 Kerne) erreicht 3,0 bis 3,2 Token/s, mit Multi-Token-Vorhersage 3,3 bis 3,8.

Auf einer GeForce RTX 4060 Ti mit 16 GB, deren Speicher ein Sechstel der Experten fasst, läuft ein Durchgang Schicht für
Schicht mit einem einzigen Vorschlag: Die Multi-Token-Vorhersage ist dort gleichauf mit dem Lesen Token für Token (jeweils
3,5 bis 3,9 Token/s), während sie zuvor die Geschwindigkeit halbierte ([ADR 0025](adr/0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md)).

`--mtp on|off` überstimmt die Wahl, die sonst der Platzierungsplan trifft.

### Auf den Zielrechnern

Mistral 5 Nano, Greedy-Erzeugung. Die Läufe unterscheiden sich in Länge und Prompt: Größenordnungen, kein Benchmark der Rechner.

| Rechner | Token/s | Was ausgeführt wurde |
| --- | --- | --- |
| Ryzen 9 3900X, 96 GiB, Radeon AI PRO R9700 32 GB (Linux) | 94 bis 103 | 256 Token, etwa 7.000 Experten im Cache der GPU, die übrigen aus dem RAM gelesen |
| Core i7-8700, 16 GB, GeForce RTX 4060 Ti 16 GB (Windows) | 3,6 | 100 Token, etwa 2.300 Experten im Cache der GPU, der Rest aus RAM und SSD |
| MacBook Air M2, 16 GB (macOS, Metal) | 2,6 | 200 Token, Rumpf und Kopf auf der GPU (4,3 GB, auf 8 Bit gerundet), ohne Experten-Cache |

## Erste Schritte

### Herunterladen

Auf der [Release-Seite](https://github.com/BareNative/LocalMind/releases) liegen Test-Binärdateien für Linux, macOS und
Windows. Das Modell ist nicht enthalten: LocalMind lädt es von Hugging Face.

- **Linux**: unter Ubuntu 26.04 gebaut; benötigt eine mindestens so neue glibc, den Vulkan-Loader (`libvulkan1`) und für
  das native Fenster WebKitGTK 6.0.
  Mit einer dedizierten AMD-Karte lässt `--copy-engines` den Mesa-Treiber die Kopiereinheiten der Karte zeigen, was er als experimentell bezeichnet: Auf unserer
  wurden Prompts 5 bis 10 % schneller gelesen. Die Option ist standardmäßig aus; der Benchmark-Modus misst, was sie auf Ihrem Rechner bringt, und schaltet sie auf Wunsch ein ([ADR 0134](adr/0134-copier-les-experts-par-les-moteurs-de-copie.md)).
- **macOS**: die LLVM-Bibliotheken, der Vulkan-Loader und MoltenVK liegen im Archiv. Die Binärdateien sind nicht
  notarisiert; führen Sie nach dem Entpacken in diesem Ordner `xattr -dr com.apple.quarantine .` aus.
- **Windows**: der Vulkan-Treiber ist der der Grafikkarte.

### Selbst bauen

Benötigt werden CMake ≥ 3.31, Ninja und ein C++23-Compiler mit Modulen (GCC 16, Clang 20+, MSVC 19.40+). Das Vulkan SDK ist
optional (Messungen und GPU-Engine). `curl` muss im PATH liegen (Downloads). Das native Fenster nutzt WebKitGTK 6.0 unter
Linux, WebView2 unter Windows und WKWebView unter macOS. Kann das Fenster nicht geöffnet werden (keine Web-Engine), nennt
LocalMind den Grund und stellt die Oberfläche stattdessen für einen Webbrowser bereit.

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build
```

WebFront wird aus `../WebFront` genommen, falls vorhanden, sonst heruntergeladen. cppmcache dient als Compiler-Launcher,
wenn es gefunden wird (`-DLOCALMIND_CPPMCACHE=<Pfad>`, um es anzugeben, `OFF`, um darauf zu verzichten).

`-DLOCALMIND_HIP=ON` ergänzt unter Linux das HIP-Backend für AMD-Karten: Zum Bauen
werden die Header von HIP 7 (`libamdhip64-dev`) benötigt, ROCm erst bei der Benutzung.

`-DLOCALMIND_CUDA=ON` ergänzt unter Linux und Windows das CUDA-Backend für NVIDIA-Karten: Zum Bauen
wird das Toolkit CUDA 12 oder 13 benötigt, zum Ausführen nur der Treiber der Karte.

### Ausführen

```sh
build/localmind                      # Oberfläche in einem nativen Fenster, im Benchmark-Modus
build/localmind --headless           # nur Server: http://127.0.0.1:9002/ im Browser öffnen
build/localmind --probe              # Hardware-Inventar als JSON
build/localmind --bench              # Durchsatzmessungen
build/localmind --inspect mistralai/NemoChonk-Nano-95B-A7B-Preview    # Inhalt und Platzierung eines Repositorys
build/localmind --suggest                                             # die für diesen Rechner vorgeschlagenen Modelle
build/localmind --run mistralai/NemoChonk-Nano-95B-A7B-Preview --prompt "Hallo" --effort low
build/localmind --run mistralai/NemoChonk-Nano-95B-A7B-Preview --image photo.jpg --prompt "Was zeigt dieses Bild?"
```

Im Headless-Modus lauscht die Oberfläche nur auf dem lokalen Rechner. Für den Fernzugriff nutzen Sie einen SSH-Tunnel oder
übergeben `--address 0.0.0.0 --allow-origin http://host:9002` (die Oberfläche hat keine Authentifizierung; die API
verlangt dagegen ein Token, siehe unten). `--allow-origin` ist die Adresse, die die anderen Rechner verwenden: Der Server antwortet
nur unter diesem und den lokalen Namen.

Modelle werden im Hugging-Face-Cache (`~/.cache/huggingface/hub`) und im Ordner von LocalMind gesucht (`--models <Ordner>`
oder `LOCALMIND_MODELS`). Ein `HF_TOKEN` wird für zugangsbeschränkte Repositorys weitergereicht.

Wenn nicht alle gerouteten Experten in den Speicher passen, werden sie gemäß dem Platzierungsplan per Direktzugriff
gelesen; `--expert-ram <GiB>` legt die Größe dieser Arena für `--run` fest (0: Gewichtsdateien bleiben in den Speicher
eingeblendet). Reicht der Speicher, liest eine dedizierte Grafikkarte die ihr fehlenden Experten aus einer solchen, im
Speicher gesperrten Arena: rund 45 GiB bei Mistral 5 Nano.
Der Treiber begrenzt den Speicher, den eine Karte erreicht, für alle Programme zusammen (mit `amdgpu` standardmäßig die
Hälfte): LocalMind lässt ihnen ein Achtel davon und liest dort dann weniger Experten ([ADR 0150](adr/0150-laisser-de-la-memoire-partagee-aux-autres-programmes.md)).

`--vram <GiB>` begrenzt den Gerätespeicher, den `--run` für die Gewichte nutzt; was nicht hineinpasst, bleibt auf der CPU.

`localmind --help` führt alle Einstellungen für Geschwindigkeit und Speicher auf, die `--run` annimmt (Threads, Kontext,
Prompt-Blöcke, Entwurfslänge…), und `--settings` gibt sie als JSON aus: Sie sind an einer Stelle deklariert
([ADR 0028](adr/0028-reglages-declares-et-choix-automatique.md)). Was nicht angegeben ist, bleibt LocalMind überlassen.

`--int8-experts` berechnet die gerouteten Experten mit ganzzahligen W4A8-Produkten (int8-Aktivierungen): auf dem Prozessor
schneller, aber nicht die Arithmetik des Trainings, die Ausgaben weichen also ab. Eine Grafikkarte, deren Treiber gepackte ganzzahlige
Skalarprodukte bietet, berechnet sie ebenso; mit jeder anderen bleiben die Experten in Gleitkomma. Die
Gleitkommaprodukte bleiben die Voreinstellung und die Referenz.

### Benchmark

```sh
build/localmind --benchmark <owner/name> [--level quick|thorough] [Einstellungen]
```

misst die angegebenen Einstellungen (ohne Angabe: was LocalMind tun würde) nach der Referenz (nur Prozessor, ohne
Multi-Token-Vorhersage) mit einem festen Satz von Prompts und gibt JSON aus: Ladezeit, Tokens pro Sekunde beim Lesen des
Prompts und beim Erzeugen (Median, kleinster und größter Lauf), Zeit bis zum ersten Token, Median und 95. Perzentil der Abstände zwischen Tokens,
Tokens pro Sekunde einer ganzen Antwort, Speicher je Bereich, Trefferquote des Experten-Caches, angenommene
Entwürfe und die Stelle, an der die Ausgaben von der Referenz abweichen ([ADR 0029](adr/0029-mesurer-les-configurations.md)).
Strg+C bricht ab. Auf dem Entwicklungsrechner dauert ein kurzer Benchmark von Mistral 5 Nano etwa fünf Minuten.

Die Ergebnisse bleiben im Datenverzeichnis von LocalMind, zusammen mit dem, worauf sie gemessen wurden: Rechner, GPU-Treiber,
Modellrevision, LocalMind-Version und wie es übersetzt wurde. `--benchmark-results <owner/name>` gibt sie aus und nennt zu jedem den Grund, warum es nicht
mehr gilt, wenn sich davon etwas geändert hat. Nichts verlässt den Rechner.

`--benchmark <owner/name> [Einstellungen] --against <id>=<Wert>` vergleicht zwei Konfigurationen in gepaarten Läufen, A B und
dann B A, und `--trace-overhead` misst, was das Aufzeichnen einer Ablaufspur kostet. Mit `--quality tests/data/quality/workload.json`
werden beide danach beurteilt, was sie berechnen, nicht nach ihrer Geschwindigkeit. Das [Protokoll](inference/mesures.md),
die [Qualitätsgrenzen](inference/qualite.md) und die [Berichte](inference/rapports.md) sind auf Französisch.

`--benchmark <owner/name> --optimise` sucht die schnellsten Einstellungen, eine nach der anderen, und behält einen Wert nur,
wenn er über die Streuung der Läufe hinaus schneller ist. Spätere Ladevorgänge wenden diese Wahl an, unter dem, was Sie selbst
festlegen, und nur solange Rechner, Treiber, Modell und Version die der Messung sind. Einstellungen, die die Antworten
verändern, werden nie für Sie gewählt.
Die Suche probiert auch HIP, CUDA, Metal oder Direct3D 12, wenn LocalMind damit gebaut wurde und sie die gewählte GPU ansteuern.

Der Abschnitt Einstellungen der Oberfläche zeigt jede Einstellung an dem Teil des Rechners, auf den sie wirkt (Prozessor,
Speicher, GPU, Massenspeicher), mit einer Zeichnung dessen, was sie tut, ob sie die Antworten verändern kann, dem verwendeten
Wert und dem, was die letzte Suche davon gemessen hat, Verluste eingeschlossen. Jede ist automatisch oder von Hand gewählt, pro
Modell gespeichert; zurück zu automatisch ist ein Klick, und eine Wahl, die ein Neuladen braucht, sagt das. `--settings <owner/name>`
gibt dieselbe Liste aus und `--choose <owner/name> id=Wert` setzt eine.

Der Abschnitt Benchmark startet eine Messung aus der Oberfläche, mit der erwarteten Dauer (eine Schätzung, als solche
gekennzeichnet), dem Fortschritt und einer Abbrechen-Taste. Seine Diagramme vergleichen die gemessenen Konfigurationen:
Geschwindigkeit der Generierung und des Prompt-Lesens mit der Streuung der Läufe, Speicher und die Wirkung jeder Einstellung
allein, Verluste eingeschlossen, mit markierter Referenz und gewählter Konfiguration. Jedes Diagramm hat eine Tabelle derselben
Werte, nicht mehr gültige Ergebnisse sind gekennzeichnet, und zwei Läufe lassen sich vergleichen oder exportieren.

### Werkzeuge

Die Oberfläche kann dem Modell einige eingebaute, nur lesende Funktionen anbieten: Datum und Uhrzeit sowie, mit
`--tools-dir <Ordner>`, das Auflisten und Lesen dieses Ordners (Verknüpfungen werden nicht verfolgt). Jeder Aufruf wartet,
bis Sie ihn genehmigen oder ablehnen; ein abgelehnter Aufruf wird nie ausgeführt. Sie sind abgeschaltet, wenn der Server über
diesen Rechner hinaus lauscht. Eigene Funktionen aus dem Werkzeugfeld werden nur angezeigt: Ein API-Client führt seine
selbst aus.

```sh
build/localmind --tools-dir ~/notes
```

## OpenAI-kompatible API

Das geladene Modell wird auf demselben Port unter `/v1` bereitgestellt:

```sh
build/localmind --headless --model mistralai/NemoChonk-Nano-95B-A7B-Preview   # oder ein Modell in der Oberfläche laden
```
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:9002/v1", api_key="unused")
for chunk in client.chat.completions.create(model="mistralai/NemoChonk-Nano-95B-A7B-Preview", stream=True,
                                            messages=[{"role": "user", "content": "Hallo"}], reasoning_effort="low"):
    delta = chunk.choices[0].delta
    print(getattr(delta, "reasoning_content", None) or delta.content or "", end="")
```

<details>
<summary><b>Details zur API</b>: Endpunkte, Einstellungen, Funktionsaufrufe, Sicherheit</summary>

- `GET /v1/models`: das geladene Modell. `POST /v1/chat/completions`: ganze Antwort oder Stream (`stream`, `stream_options.include_usage`).
- Der Gedankengang des Modells (`[THINK]`) kommt getrennt in `reasoning_content` (Message oder Delta), nie in `content`.
- Einstellungen: `reasoning_effort` (`minimal` und `low` bedeuten `low`, `medium` und `high` bedeuten `high`, `xhigh` und
  `max` bedeuten `max`; fehlt er: Vorgabe des Modells), `temperature`, `top_p`, `min_p` (nicht Teil der OpenAI-API:
  `extra_body={"min_p": 0.01}` im Python-Client), `seed`, `max_tokens` oder `max_completion_tokens` (Vorgabe 4.096).
- `model` ist der Name des geladenen Modells (wie in `/v1/models` oder dessen letzter Teil); jeder andere Name erhält 404
  statt einer Antwort des falschen Modells.
- Ein Client, der geht (oder dessen Anfrage abläuft), bricht die Erzeugung ab, auch während der Prompt gelesen wird: Der
  Server sendet bei Stille alle 5 s einen SSE-Kommentar (`: keep-alive`) oder ein Leerzeichen, um das zu bemerken.
- Funktionsaufrufe im Mistral-Format: `tools` wird in den Prompt geschrieben (`[AVAILABLE_TOOLS]`), Aufrufe des Modells
  (`[TOOL_CALLS]name[ARGS]{arguments}`) erscheinen in `tool_calls` (beim Streaming: der Name einmal, dann die Argumente
  stückweise; `finish_reason` ist `tool_calls`), Ergebnisse gehen in `tool`-Nachrichten zurück (`[TOOL_RESULTS]`). Das
  Modell entscheidet allein über einen Aufruf: `tool_choice` ist `auto` oder `none`, nie eine erzwungene Funktion;
  `strict: true` wird abgelehnt (400), da die Argumente nicht an das Schema gebunden sind. Das Prompt-Format wird Token für
  Token mit `mistral-common` verglichen.
- Eine einzige Antwortvariante (`n = 1`); Antworten sind Text, Bilder werden als `data:`-URLs in `image_url`-Teilen übergeben. Mit Mistral 5 auf einer Vulkan-GPU werden bis zu vier Anfragen gemeinsam beantwortet; solche mit einem Bild oder einem `seed` sowie jedes andere Modell kommen nacheinander an die Reihe.
- Auf dem lokalen Rechner (Vorgabe) steht die API ihren Clients offen, nicht aber Webseiten anderer Sites
  (`Origin`-Header) oder hierher zeigenden Namen (`Host`-Header). Mit `--address 0.0.0.0` (oder einer anderen nicht lokalen
  Adresse) ist ein Zugriffstoken Pflicht: `--api-token <Token>` oder `LOCALMIND_API_TOKEN`, sonst erzeugt LocalMind eines
  und gibt es beim Start aus. Der Client übergibt es als API-Schlüssel (`Authorization: Bearer <Token>`); ein fehlendes
  oder falsches Token erhält 401. `--api-token` kann die API auch lokal schützen. Das Token schützt nur `/v1`: Die
  Oberfläche bleibt ohne Authentifizierung, und die API hat weder TLS noch CORS (für nicht vertrauenswürdige Netze
  SSH-Tunnel oder TLS-Proxy verwenden).
- `--mock-model <tekken.json>` stellt ein geskriptetes Modell bereit (echter Tokenizer, feste Antworten), um Clients oder
  die CI ohne die 59 GiB zu testen: `tools/check_openai_client.py` führt damit Gespräche über den Python-Client von OpenAI.

</details>

## Tests

Die Tests sind Szenarien des BDD-Frameworks von WebFront; CTest zählt eines je Szenario und überspringt jene, die die
Maschine nicht ausführen kann. `build/localmind_tests --list` listet sie, `--exact "<Titel>"` startet eines. Zusätzliche
Prüfungen werden über Umgebungsvariablen aktiviert:

- `LOCALMIND_TEST_TEKKEN=<tekken.json>`: Vergleich des Tokenizers Token für Token mit den IDs von `mistral-common` (in der CI);
- `LOCALMIND_TEST_TEKKEN_DIR=<Ordner>`: dasselbe für die Versionen v3 bis v13, jede aus `<Version>/tekken.json` gelesen;
- `LOCALMIND_TEST_SPM=<tokenizer.model.v3>`: dasselbe für den SentencePiece-Tokenizer von Mistral 7B Instruct v0.3;
- `LOCALMIND_TEST_SOFTWARE_GPU=1`: Vergleich der Vulkan-Produkte mit denen der CPU auf einem Software-Rasterizer
  (lavapipe, mit `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`), wie in der CI unter Linux;
- `LOCALMIND_TEST_MODEL=<owner/name>`: ein langer Lauf mit dem echten Modell (standardmäßig 2.600 Token, jenseits von
  `dsa.topk`). Einstellbar über `LOCALMIND_TEST_GPU=<Vulkan-Index>` (sonst CPU) und `LOCALMIND_TEST_CONTEXT=<Token>`;
  geprüft werden die Auswahl des Indexers, der FP8-Cache und die Antwort.

## Dokumentation

Die folgende Dokumentation ist auf Französisch.

- [ARCHITECTURE.md](ARCHITECTURE.md): Codeaufbau, Platzierung, Engine, Roadmap.
- [inference/](inference): Entwurf einer Engine mit mehreren Backends (CUDA, ROCm, Metal und weitere), in den Issues verfolgt.
- [adr/](adr): Architekturentscheidungen und ihre Gründe.
- [spec/](spec): Modellspezifikationen aus der Referenzimplementierung von Mistral (lineare GDP-Attention, Sparse
  Attention, MXFP8, MTP).
- [AGENTS.md](../AGENTS.md): Hinweise für Beiträge.

## Lizenz

LocalMind steht unter der [Open-Source-Lizenz für die Europäische Union 1.2](../LICENSE) (`SPDX-License-Identifier: EUPL-1.2`)
oder unter gesonderten kommerziellen Bedingungen zur Verfügung: siehe [LICENSING.md](../LICENSING.md) und
[ADR 0038](adr/0038-double-licence-eupl-ou-commerciale.md). Die Versionen bis v0.2 bleiben unter Apache-2.0 OR CECILL-B.
Beiträge sind nur auf Einladung möglich ([CONTRIBUTING.md](../CONTRIBUTING.md)). Modellgewichte unterliegen der Lizenz ihrer
Urheber.
