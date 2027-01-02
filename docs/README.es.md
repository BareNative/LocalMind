<div align="center">

# LocalMind

**Ejecute en local Mistral 5 y otros grandes modelos de lenguaje, en cualquier equipo.**

Motor de inferencia local de Mistral 5 en C++23 · GPU con Vulkan · API compatible con OpenAI · sin Python

[![CI](https://github.com/BareNative/LocalMind/actions/workflows/ci.yml/badge.svg)](https://github.com/BareNative/LocalMind/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/BareNative/LocalMind)](https://github.com/BareNative/LocalMind/releases)
[![Licencia](https://img.shields.io/badge/licence-EUPL--1.2%20OR%20commercial-blue)](../LICENSE)

[English](../README.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · **Español**

</div>

LocalMind es un motor y una interfaz de código abierto para la **inferencia local de LLM** cuyo objetivo es **funcionar en cualquier equipo**:
con una tarjeta gráfica grande, pequeña o ninguna. Un modelo no tiene que caber en la tarjeta gráfica: LocalMind mide lo que la máquina puede hacer
realmente (caudal de memoria, PCIe y SSD), reparte los pesos entre VRAM, RAM y SSD según esas medidas y lo muestra en vivo.

El objetivo principal es **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`: 95.000 millones de parámetros, de
los cuales 6.700 millones activos por token, 59 GiB). Es una mezcla de expertos en la que cada token lee solo 280 de los
14.336 expertos, lo que hace viable repartirlo en tres niveles de almacenamiento. También ejecuta los modelos Mistral densos (7B v0.3, Nemo, Small, Ministral, Ministral 3) y Mistral Small 4.

Escrito en C++23 (módulos), con [WebFront](https://github.com/ambroise-leclerc/WebFront) para la interfaz y
[cppmcache](https://github.com/ambroise-leclerc/cppmcache) como caché de compilación.

## Por qué LocalMind

- **Modelos más grandes que su VRAM**: tres niveles de almacenamiento, con los expertos más usados cerca del cálculo.
- **Colocación medida**: el plan parte de los caudales de su máquina, no de su ficha técnica.
- **Mistral 5 ante todo**: Mistral 5 Nano, una mezcla de expertos de 95.000 millones de parámetros, es el objetivo principal.
- **Hoy Vulkan, después más motores**: ROCm, CUDA y otros son el siguiente paso; sin GPU, trabaja el motor CPU.
- **API lista para conectar**: compatible con OpenAI, con flujo, razonamiento aparte y llamada a funciones.
- **Sus datos se quedan en casa**: la inferencia se ejecuta en su equipo; el modelo se descarga una vez de Hugging Face.
- **Usted ve lo que ocurre**: hardware, colocación, motor y peticiones en vivo.
- **Contrastado con referencias**: tokenizadores con `mistral-common`, modelos densos con `transformers`.

## Recorrido

La interfaz está por ahora en francés.

**El modo de prueba**: abierto sin opciones, LocalMind muestra lo que vale la máquina. Prueba sus optimizaciones una a una, da una puntuación y ordena las mejores configuraciones para elegir. Lo que hace las respuestas menos fieles se mide aparte, dice cuántos tokens cambia y nunca se activa solo. Después propone los modelos y las cuantizaciones adecuados para la máquina.

![Modo de prueba: la máquina dibujada, la optimización a prueba frente a la actual y la clasificación provisional (cifras de ejemplo)](images/benchmark.png)

**La máquina**: componentes, buses y caudales medidos, en vivo.

![Vista de la máquina: SSD, procesador, memoria y GPU unidos por sus buses, con los caudales medidos](images/machine.png)

**La colocación**: de qué se compone un modelo y dónde iría cada parte.

![Ficha del modelo: composición de los pesos y reparto entre VRAM, RAM y SSD](images/models.png)

**La conversación**: la respuesta, el tiempo de cada parte del modelo y la caché de expertos.

![Conversación con Mistral 5 Nano junto a las cifras del motor](images/chat.png)

**Seguimiento en vivo**: razonamiento, cronología del motor y llamadas a herramientas, para peticiones de la interfaz o de la API.

![Paneles de seguimiento de una petición: razonamiento, motor y herramientas](images/live.png)

**Dentro del modelo**: a petición, los expertos por los que pasa cada token, dónde se calcularon y la intensidad de cada flujo residual a lo largo de las capas. Un segundo interruptor añade el espacio latente: una nube de los tokens según sus estados ocultos, y lo que el modelo respondería si se detuviera en cada capa. Muestra el texto de los tokens; los estados se quedan en memoria y se olvidan al cerrar la vista. Cada uno de estos paneles puede pasar a su propia ventana.

## Estado

| Parte | Estado |
| --- | --- |
| Inventario de hardware, telemetría, sondas de caudal (RAM, PCIe, SSD) | funciona en Linux y Windows (en Windows, sin la temperatura del procesador); en macOS, las sondas se han ejecutado en un Apple M2 |
| Hugging Face: búsqueda, lectura de un repositorio sin descargarlo, descargas reanudables | funciona |
| Planificador de colocación VRAM / RAM / SSD | funciona; las velocidades se estiman a partir de los caudales |
| Tokenizadores Tekken (v3 a v15) y SentencePiece (v3), con sus formatos de conversación | funciona; comparado token a token con `mistral-common` |
| Motor Mistral 5 Nano en CPU (referencia) | funciona: texto, razonamiento, emulación FP8 del entrenamiento |
| API HTTP compatible con OpenAI (flujo, razonamiento aparte, llamada a funciones) | funciona en local; probada con el cliente Python de OpenAI |
| Motor GPU Vulkan: tronco y cabeza en VRAM, caché de expertos llenada bajo demanda, expertos ausentes calculados por la CPU | funciona en Radeon (RADV), en una GeForce RTX 4060 Ti (Windows) y en un Apple M2 de 16 GB (MoltenVK), sin caché de expertos en este último; aún no probado en Intel |
| Motor HIP para tarjetas AMD, elegido con `--device-api hip` ([mediciones](inference/hip.md), en francés) | opcional, solo en Linux, compilado con `-DLOCALMIND_HIP=ON`; probado únicamente en una Radeon AI PRO R9700; vuelve a Vulkan, e indica por qué, cuando no puede funcionar |
| Motor CUDA para tarjetas NVIDIA, usado por defecto donde está compilado, salvo si la tarjeta verifica los tokens del modelo borrador; `--device-api vulkan` para Vulkan ([mediciones](inference/cuda.md), en francés) | opcional, en Linux y Windows, compilado con `-DLOCALMIND_CUDA=ON`; probado únicamente en una GeForce RTX 4060 Ti; vuelve a Vulkan, e indica por qué, cuando no puede funcionar |
| Motor Metal para chips de Apple, el predeterminado en ellos (`--device-api vulkan` para el otro) ([mediciones](inference/metal.md), en francés) | compilado por defecto, a partir de macOS 15; probado únicamente en un M2; vuelve a Vulkan, e indica por qué, cuando no puede funcionar |
| Motor Direct3D 12 para Windows, elegido con `--device-api d3d12` ([mediciones](inference/d3d12.md), en francés) | compilado por defecto en Windows; probado únicamente en una GeForce RTX 4060 Ti; vuelve a Vulkan, e indica por qué, cuando no puede funcionar |
| Predicción multitoken (MTP): borrador de tres tokens juzgado por el tronco | funciona; acelera en CPU, y con Vulkan en una tarjeta gráfica que lee todos los expertos en RAM; en otro caso no se carga ([ADR 0122](adr/0122-charger-le-drafter-a-cote-d-une-carte-qui-lit-tous-les-experts.md), [ADR 0010](adr/0010-charger-le-drafter-la-ou-il-accelere.md), [ADR 0025](adr/0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md)) |
| Nivel SSD: los expertos que no caben en la RAM se leen con E/S directa en una arena en RAM ([ADR 0013](adr/0013-lectures-directes-des-experts.md)) | funciona en Linux, Windows y macOS |
| Perfil de uso de los expertos, conservado de una sesión a otra usado por el planificador y para llenar las cachés de expertos al cargar ([ADR 0014](adr/0014-profil-d-usage-des-experts.md)) | funciona |
| Expertos enrutados de un bloque lanzados antes de su mezclador, durante la generación ([ADR 0015](adr/0015-experts-lances-avant-le-melangeur.md)) | funciona; con GPU, de un 8 a un 14 % más de tokens/s, sin ella ninguna ganancia |
| Imágenes (PNG, JPEG) con Mistral 5 Nano, en la interfaz, la API y con `--run --image` | funciona; para una imagen de 1024×768 en la máquina de desarrollo, la respuesta empieza tras unos 75 s, 12 de ellos en el codificador de visión en la GPU; en la CPU, solo el codificador tarda unos dos minutos y medio |
| Modelos Mistral densos (7B v0.3, Nemo, Small, Ministral) | se ejecutan en la CPU, las capas que caben en la VRAM en la GPU; logits comparados con `transformers`. los archivos GGUF de estos modelos (Q8_0, Q6_K, Q4_K, [ADR 0019](adr/0019-lire-les-gguf-des-modeles-denses.md)) también se ejecutan, elegidos como `repositorio:cuantización`; Mistral 7B Instruct v0.3 en Q4_K_M da las mismas palabras en la CPU y en la GPU. Ministral 3 se ejecuta con sus pesos FP8 publicados ([ADR 0087](adr/0087-lire-ministral-3-en-fp8.md)), solo con texto |
| Mistral Small 4 (119B, 128 expertos por capa) | solo con texto; comparado con `transformers` en un pequeño modelo aleatorio, y después ejecutado con sus pesos publicados (121 GB); la CPU calcula los expertos que no caben en la VRAM: de 2 a 3,5 tokens/s con 32 GB de VRAM y 96 GB de RAM ([ADR 0096](adr/0096-mistral-small-4-dans-le-moteur-dense.md), [ADR 0097](adr/0097-suivre-apply-scale-pour-l-attention-latente.md)) |

## Rendimiento

Medido en la máquina de desarrollo (Ryzen 9 3900X, 96 GiB de DDR4, Radeon AI PRO R9700 de 32 GB, Linux, RADV), Mistral 5
Nano, 256 tokens a temperatura 0 por la API, con los ajustes por defecto de la versión 0.7 y los motores de copia de la tarjeta (tres ejecuciones cada uno, 20 segundos después de que el modelo esté listo):

| Prompt | Primer token | Generación (tokens/s) |
| --- | --- | --- |
| Prosa, 2.077 tokens | de 1,1 a 1,2 s | de 94 a 95 |
| Código, 2.077 tokens | de 1,2 a 1,3 s | 101 |
| Prosa, 11.439 tokens | de 5,3 a 5,4 s | de 102 a 103 |

Dos peticiones respondidas a la vez, con prompts cortos, dan de 125 a 129 tokens/s en total, y cuatro dan de 175 a 182 ([mediciones](adr/0199-repondre-a-plusieurs-demandes-a-la-fois.md), en francés).

Por defecto, algunas matrices de la tarjeta se redondean a seis bits por peso, donde la tarjeta tiene matrices cooperativas para ellas o funciona con CUDA, y a un byte en las demás. Esto cambia las respuestas;
`--six-bit-trunk off` conserva un byte: entre un 3 % más rápido y un 14 % más lento según el texto, con respuestas algo más cercanas a las del modelo ([ADR 0175](adr/0175-arrondir-sur-six-bits-par-defaut.md)).
`--whole-trunk off` devuelve los valores del modelo, a entre 59 y 68 tokens/s con la versión 0.4 ([ADR 0152](adr/0152-arrondir-par-defaut-les-matrices-bf16-de-la-carte.md)).
La CPU sola (12 núcleos) da de 3,0 a 3,2 tokens/s, y de 3,3 a 3,8 con la predicción multitoken.

En una GeForce RTX 4060 Ti de 16 GB, cuya memoria contiene la sexta parte de los expertos, una pasada va capa por capa con
una sola propuesta: la predicción multitoken iguala allí a la lectura token a token (de 3,5 a 3,9 tokens/s en ambos casos),
cuando antes reducía la velocidad a la mitad ([ADR 0025](adr/0025-mtp-quand-la-carte-ne-garde-qu-une-partie-des-experts.md)).

`--mtp on|off` fuerza la decisión que en otro caso toma el plan de colocación.

### En las máquinas objetivo

Mistral 5 Nano, generación voraz. Las ejecuciones difieren en longitud y en prompt: son órdenes de magnitud, no una comparativa de las máquinas.

| Máquina | tokens/s | Qué se ejecutó |
| --- | --- | --- |
| Ryzen 9 3900X, 96 GiB, Radeon AI PRO R9700 de 32 GB (Linux) | de 94 a 103 | 256 tokens, unos 7.000 expertos en la caché de la GPU, los demás leídos de la RAM |
| Core i7-8700, 16 GB, GeForce RTX 4060 Ti de 16 GB (Windows) | 3,6 | 100 tokens, unos 2300 expertos en la caché de la GPU, el resto desde la RAM y el SSD |
| MacBook Air M2, 16 GB (macOS, Metal) | 2,6 | 200 tokens, tronco y cabeza en la GPU (4,3 GB, redondeados a 8 bits), sin caché de expertos |

## Primeros pasos

### Descargar

La [página de versiones](https://github.com/BareNative/LocalMind/releases) ofrece binarios de prueba para Linux, macOS y
Windows. El modelo no va incluido: LocalMind lo descarga de Hugging Face.

- **Linux**: compilado en Ubuntu 26.04; necesita una glibc al menos tan reciente, el cargador Vulkan (`libvulkan1`) y, para
  la ventana nativa, WebKitGTK 6.0.
  Con una tarjeta AMD dedicada, `--copy-engines` hace que el controlador Mesa muestre los motores de copia de la tarjeta, algo que él llama experimental: en la
  nuestra los prompts se leían entre un 5 y un 10 % más rápido. Está desactivada por defecto; el modo de prueba mide lo que aporta en su equipo y la activa si usted quiere ([ADR 0134](adr/0134-copier-les-experts-par-les-moteurs-de-copie.md)).
- **macOS**: las bibliotecas de LLVM, el cargador Vulkan y MoltenVK van en el archivo. Los binarios no están notarizados;
  tras descomprimir, ejecute `xattr -dr com.apple.quarantine .` en esa carpeta.
- **Windows**: el controlador Vulkan es el de la tarjeta gráfica.

### Compilar

Necesita CMake ≥ 3.31, Ninja y un compilador C++23 con módulos (GCC 16, Clang 20+, MSVC 19.40+). El SDK de Vulkan es
opcional (sondas y motor GPU). `curl` debe estar en el PATH (descargas). La ventana nativa usa WebKitGTK 6.0 en Linux,
WebView2 en Windows y WKWebView en macOS. Cuando la ventana no puede abrirse (no hay motor web), LocalMind explica
por qué y sirve la interfaz para un navegador web.

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build
```

WebFront se toma de `../WebFront` si existe; si no, se descarga. cppmcache se usa como lanzador del compilador si se
encuentra (`-DLOCALMIND_CPPMCACHE=<ruta>` para indicarlo, `OFF` para prescindir de él).

`-DLOCALMIND_HIP=ON` añade en Linux el backend HIP para tarjetas AMD: para compilar
necesita las cabeceras de HIP 7 (`libamdhip64-dev`), y ROCm solo cuando se usa.

`-DLOCALMIND_CUDA=ON` añade en Linux y Windows el backend CUDA para tarjetas NVIDIA: para compilar
necesita el kit CUDA 12 o 13, y para ejecutarse solo el controlador de la tarjeta.

### Ejecutar

```sh
build/localmind                      # interfaz en una ventana nativa, en el modo de prueba
build/localmind --headless           # solo servidor: abrir http://127.0.0.1:9002/ en un navegador
build/localmind --probe              # inventario de hardware en JSON
build/localmind --bench              # sondas de caudal
build/localmind --inspect mistralai/NemoChonk-Nano-95B-A7B-Preview    # contenido y colocación de un repositorio
build/localmind --suggest                                             # los modelos propuestos para esta máquina
build/localmind --run mistralai/NemoChonk-Nano-95B-A7B-Preview --prompt "Hola" --effort low
build/localmind --run mistralai/NemoChonk-Nano-95B-A7B-Preview --image photo.jpg --prompt "¿Qué muestra esta imagen?"
```

En modo headless la interfaz solo escucha en la máquina local. Para acceder a distancia, use un túnel SSH o indique
`--address 0.0.0.0 --allow-origin http://host:9002` (la interfaz no tiene autenticación; la API sí exige un token, véase
más abajo). `--allow-origin` es la dirección que escriben las demás máquinas: el servidor no responde con ningún otro nombre, salvo los
locales.

Los modelos se buscan en la caché de Hugging Face (`~/.cache/huggingface/hub`) y en la carpeta de LocalMind
(`--models <carpeta>` o `LOCALMIND_MODELS`). Un `HF_TOKEN` se transmite para los repositorios de acceso restringido.

Cuando los expertos enrutados no caben todos en la memoria, se leen con E/S directa, según el plan de colocación;
`--expert-ram <GiB>` fija el tamaño de esa arena para `--run` (0: los ficheros de pesos quedan proyectados en memoria).
Cuando la memoria lo permite, una tarjeta dedicada lee los expertos que le faltan en una arena así, bloqueada en memoria:
unos 45 GiB con Mistral 5 Nano.
El controlador limita la memoria que alcanza una tarjeta, para todos los programas juntos (la mitad por defecto con
`amdgpu`): LocalMind les deja un octavo, y entonces lee allí menos expertos ([ADR 0150](adr/0150-laisser-de-la-memoire-partagee-aux-autres-programmes.md)).

`--vram <GiB>` limita la memoria del dispositivo que `--run` dedica a los pesos; lo que no cabe se queda en la CPU.

`localmind --help` enumera todos los ajustes de velocidad y memoria que admite `--run` (hilos, contexto, bloques del prompt,
longitud del borrador…), y `--settings` los escribe en JSON: se declaran en un único sitio
([ADR 0028](adr/0028-reglages-declares-et-choix-automatique.md)). Lo que no se indica queda a criterio de LocalMind.

`--int8-experts` calcula los expertos enrutados con productos enteros W4A8 (activaciones int8): más rápidos en el
procesador, pero no son la aritmética del entrenamiento, así que las salidas difieren. Una tarjeta cuyo controlador ofrece productos escalares
enteros empaquetados los calcula del mismo modo; con cualquier otra, los expertos siguen en coma flotante. Los productos
en coma flotante siguen siendo el ajuste por defecto y la referencia.

### Benchmark

```sh
build/localmind --benchmark <owner/name> [--level quick|thorough] [ajustes]
```

mide los ajustes indicados (sin ninguno, lo que haría LocalMind) después de la referencia (solo procesador, sin predicción de
varios tokens) con un conjunto fijo de prompts, y escribe JSON: tiempo de carga, tokens por segundo al leer el prompt y al
generar (mediana, mínima y máxima de las pasadas), tiempo hasta el primer token, mediana y percentil 95 de los intervalos entre
tokens, tokens por segundo de una respuesta entera, memoria por dominio, tasa de aciertos de la caché de expertos, borradores aceptados y
dónde las salidas se apartan de las de la referencia ([ADR 0029](adr/0029-mesurer-les-configurations.md)). Ctrl+C lo detiene.
En la máquina de desarrollo, un benchmark rápido de Mistral 5 Nano tarda unos cinco minutos.

Los resultados se guardan en la carpeta de datos de LocalMind junto con aquello sobre lo que se midieron: máquina,
controladores de la GPU, revisión del modelo, versión de LocalMind y cómo se compiló. `--benchmark-results <owner/name>` los escribe y dice de
cada uno por qué ya no vale cuando algo de eso ha cambiado. Nada sale de la máquina.

`--benchmark <owner/name> [ajustes] --against <id>=<valor>` compara dos configuraciones en pasadas emparejadas, A B y luego
B A, y `--trace-overhead` mide lo que cuesta registrar una traza. Con `--quality tests/data/quality/workload.json`,
ambas se juzgan por lo que calculan y no por su velocidad. El [protocolo](inference/mesures.md), los
[márgenes de calidad](inference/qualite.md) y los [informes](inference/rapports.md) están en francés.

`--benchmark <owner/name> --optimise` busca los ajustes más rápidos, uno por uno, y solo conserva un valor cuando es más rápido
más allá de la dispersión de las pasadas. Las cargas siguientes aplican esa elección, por debajo de lo que usted fije, y solo
mientras la máquina, los controladores, el modelo y la versión sean los de la medición. Los ajustes que cambian las respuestas
nunca se eligen por usted.
La búsqueda prueba también HIP, CUDA, Metal o Direct3D 12 si LocalMind se compiló con ellos y controlan la GPU elegida.

La sección Ajustes de la interfaz muestra cada ajuste sobre la parte de la máquina en la que actúa (procesador, memoria, GPU,
almacenamiento), con un dibujo de lo que hace, si puede cambiar las respuestas, el valor en uso y lo que la última búsqueda
midió de él, pérdidas incluidas. Cada uno es automático o elegido a mano, guardado por modelo; volver a automático es un clic, y
una elección que exige recargar lo dice. `--settings <owner/name>` escribe la misma lista y `--choose <owner/name> id=valor` fija uno.

La sección Benchmark inicia una medición desde la interfaz, con la duración prevista (una estimación, dicha como tal), el
avance y un botón para cancelar. Sus gráficos comparan las configuraciones medidas: velocidad de generación y de lectura del
prompt con la dispersión de las pasadas, memoria y el efecto de cada ajuste por separado, pérdidas incluidas, con la referencia y
la configuración elegida marcadas. Cada gráfico tiene la tabla de los mismos valores, los resultados que ya no valen se señalan y
dos mediciones se pueden comparar o exportar.

### Herramientas

La interfaz puede ofrecer al modelo algunas funciones integradas de solo lectura: la fecha y la hora y, con
`--tools-dir <carpeta>`, el listado y la lectura de esa carpeta (no se siguen los enlaces). Cada llamada espera a que usted
la apruebe o la rechace; una llamada rechazada nunca se ejecuta. Se desactivan cuando el servidor escucha más allá de esta
máquina. Sus propias funciones, escritas en el panel de herramientas, solo se muestran: un cliente de la API ejecuta las
suyas.

```sh
build/localmind --tools-dir ~/notes
```

## API compatible con OpenAI

El modelo cargado se sirve en el mismo puerto, bajo `/v1`:

```sh
build/localmind --headless --model mistralai/NemoChonk-Nano-95B-A7B-Preview   # o cargar un modelo en la interfaz
```
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:9002/v1", api_key="unused")
for chunk in client.chat.completions.create(model="mistralai/NemoChonk-Nano-95B-A7B-Preview", stream=True,
                                            messages=[{"role": "user", "content": "Hola"}], reasoning_effort="low"):
    delta = chunk.choices[0].delta
    print(getattr(delta, "reasoning_content", None) or delta.content or "", end="")
```

<details>
<summary><b>Detalles de la API</b>: puntos de acceso, ajustes, llamada a funciones, seguridad</summary>

- `GET /v1/models`: el modelo cargado. `POST /v1/chat/completions`: respuesta completa o en flujo (`stream`, `stream_options.include_usage`).
- El razonamiento del modelo (`[THINK]`) se devuelve aparte, en `reasoning_content` (mensaje o delta), nunca en `content`.
- Ajustes: `reasoning_effort` (`minimal` y `low` equivalen a `low`, `medium` y `high` a `high`, `xhigh` y `max` a `max`; si
  falta: el valor del modelo), `temperature`, `top_p`, `min_p` (fuera de la API de OpenAI: `extra_body={"min_p": 0.01}` con
  el cliente Python), `seed`, `max_tokens` o `max_completion_tokens` (4.096 por defecto).
- `model` es el nombre del modelo cargado (el de `/v1/models`, o su última parte); cualquier otro nombre recibe 404 en vez
  de una respuesta del modelo equivocado.
- Un cliente que se va (o cuya petición expira) detiene la generación, incluso durante la lectura del prompt: el servidor
  envía un comentario SSE (`: keep-alive`) o un espacio cada 5 s de inactividad para advertirlo.
- Llamada a funciones en el formato de Mistral: `tools` se escribe en el prompt (`[AVAILABLE_TOOLS]`), las llamadas del
  modelo (`[TOOL_CALLS]nombre[ARGS]{argumentos}`) llegan en `tool_calls` (en flujo: el nombre una vez y luego los argumentos
  por partes; `finish_reason` vale `tool_calls`) y los resultados vuelven en mensajes `tool` (`[TOOL_RESULTS]`). El modelo
  decide solo si llama a una función: `tool_choice` vale `auto` o `none`, nunca una función impuesta; `strict: true` se
  rechaza (400), pues los argumentos no se restringen al esquema. El formato del prompt se compara token a token con
  `mistral-common`.
- Una sola opción (`n = 1`); las respuestas son texto y las imágenes se dan como URL `data:` en partes `image_url`. Con Mistral 5 en una GPU Vulkan, hasta cuatro peticiones se responden a la vez; las que llevan una imagen o un `seed`, y cualquier otro modelo, esperan su turno.
- En la máquina local (por defecto), la API está abierta a sus clientes pero no a páginas web de otros sitios (cabecera
  `Origin`) ni a nombres que apunten aquí (cabecera `Host`). Con `--address 0.0.0.0` (o cualquier dirección no local) se
  exige un token: `--api-token <token>` o `LOCALMIND_API_TOKEN`; si no, LocalMind genera uno y lo muestra al arrancar. El
  cliente lo envía como clave de API (`Authorization: Bearer <token>`); un token ausente o erróneo recibe 401.
  `--api-token` también puede proteger la API en local. El token solo protege `/v1`: la interfaz sigue sin autenticación y
  la API no tiene TLS ni CORS (use un túnel SSH o un proxy TLS para salir de una red de confianza).
- `--mock-model <tekken.json>` sirve un modelo guionizado (el tokenizador real, respuestas fijas) para probar un cliente o
  la CI sin los 59 GiB: `tools/check_openai_client.py` mantiene conversaciones con él mediante el cliente Python de OpenAI.

</details>

## Pruebas

Las pruebas son escenarios del framework BDD de WebFront; CTest cuenta uno por escenario y omite los que la máquina no
puede ejecutar. `build/localmind_tests --list` los enumera y `--exact "<título>"` ejecuta uno. Hay controles adicionales
que se activan con variables de entorno:

- `LOCALMIND_TEST_TEKKEN=<tekken.json>`: el tokenizador se compara token a token con los ids de `mistral-common` (lo hace la CI);
- `LOCALMIND_TEST_TEKKEN_DIR=<carpeta>`: lo mismo para las versiones v3 a v13, cada una leída de `<versión>/tekken.json`;
- `LOCALMIND_TEST_SPM=<tokenizer.model.v3>`: lo mismo para el tokenizador SentencePiece de Mistral 7B Instruct v0.3;
- `LOCALMIND_TEST_SOFTWARE_GPU=1`: los productos Vulkan se comparan además con los de la CPU en un rasterizador por software
  (lavapipe, con `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`), como hace la CI en Linux;
- `LOCALMIND_TEST_MODEL=<owner/name>`: una ejecución larga con el modelo real (2.600 tokens por defecto, más allá de
  `dsa.topk`). Se ajusta con `LOCALMIND_TEST_GPU=<índice Vulkan>` (si no, CPU) y `LOCALMIND_TEST_CONTEXT=<tokens>`;
  comprueba la selección del indexador, la caché en FP8 y la respuesta.

## Documentación

La documentación siguiente está en francés.

- [ARCHITECTURE.md](ARCHITECTURE.md): organización del código, colocación, motor, hoja de ruta.
- [inference/](inference): diseño de un motor con varios backends (CUDA, ROCm, Metal y otros), seguido en las incidencias.
- [adr/](adr): las decisiones de arquitectura y sus motivos.
- [spec/](spec): especificaciones del modelo tomadas de la implementación de referencia de Mistral (atención lineal GDP,
  atención dispersa, MXFP8, MTP).
- [AGENTS.md](../AGENTS.md): cómo contribuir.

## Licencia

LocalMind está disponible bajo la [Licencia Pública de la Unión Europea 1.2](../LICENSE) (`SPDX-License-Identifier: EUPL-1.2`)
o bajo condiciones comerciales acordadas por separado: véanse [LICENSING.md](../LICENSING.md) y el
[ADR 0038](adr/0038-double-licence-eupl-ou-commerciale.md). Las versiones hasta la v0.2 siguen bajo Apache-2.0 OR CECILL-B.
Las contribuciones son solo por invitación ([CONTRIBUTING.md](../CONTRIBUTING.md)). Los pesos de los modelos tienen la licencia
de sus autores.
