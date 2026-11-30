# Despliegue en el cluster de exdev

Una imagen: FastAPI sirve el visor y contesta las preguntas frecuentes con
respuestas grabadas. Lo que el visitante dice lo transcribe Whisper y lo
empareja un modelo de embeddings; lo que no es frecuente lo contesta un LLM de
1,2B con los documentos del museo y lo dice la voz en vivo. Todo dentro del
contenedor, sin ninguna clave de API.

> [!NOTE]
> Hasta octubre de 2026 la imagen compilaba además un `llama-server` que ya no
> arrancaba nadie. Ahora compila la rueda de `llama-cpp-python`, que es lo que
> usan la voz en vivo y el LLM. Las cifras de RAM y CPU de más abajo se
> midieron con el chat anterior y están pendientes de re-medir.

> [!WARNING]
> **Esta imagen nunca se ha construido.** Se escribió en una máquina sin Docker,
> así que el `Dockerfile` está sin verificar: lo único comprobado es que las
> dependencias resuelven para `linux/amd64` con `torch==2.14.0+cpu` y sin
> paquetes de NVIDIA. Da por hecho que el primer `docker build` va a fallar en
> algo y reserva tiempo para ello. Los puntos más frágiles son la compilación de
> `llama-cpp-python` y que `assets/gabriela.glb` exista antes de construir.

## Antes de construir

Dos archivos no están en el repositorio y el build los necesita:

1. **`assets/gabriela.glb`** — el busto. Se genera con el pipeline, que requiere
   descargar FLAME a mano (ver el README principal). Sin él, `docker build` falla
   en el `COPY`, que es mejor que descubrirlo con el contenedor ya desplegado.

   ```bash
   uv run python pipeline/convert_flame.py
   uv run python pipeline/fit_face.py assets/fotos/mistral-1946-frontal.jpg
   uv run python pipeline/export_glb.py
   ```

2. **`assets/voz/referencia.wav` y `referencia.txt`** — la voz de referencia.
   Estos **no** van en la imagen: se montan en tiempo de ejecución, para no
   redistribuir una grabación cuya licencia hay que respetar. El contenedor se
   niega a arrancar sin ellos, con un mensaje que lo dice.

## Construir y publicar

Lo normal es dejárselo a GitHub Actions (abajo). A mano:

```bash
docker build --platform linux/amd64 -t ghcr.io/exdevutem/gabriela-mistral:0.1.0 .
docker push ghcr.io/exdevutem/gabriela-mistral:0.1.0
```

El build compila la rueda de `llama-cpp-python` en un stage aparte, porque no
publican ruedas de Linux para Python 3.13; la imagen final sólo la instala, sin
compilador.

**`GGML_NATIVE=OFF` no se toca.** Con él encendido, el compilador usa las
instrucciones del runner que construye la imagen —AVX-512 en cualquier CI
moderno— y el binario muere con `SIGILL` en los Xeon del cluster, que son más
viejos. Apagado, hay que nombrar las extensiones: el build pide AVX2 + FMA, que
tiene cualquier Xeon desde Haswell (2013). Si el nodo es anterior,
`--build-arg LLAMA_CPU="-DGGML_AVX=ON"`.

**La voz en vivo necesita su GGUF**: sin `HF_TOKEN` en el contenedor, hay que
copiarlo a `/modelos/` (el afinado `neutts-gabriela-f16.gguf`, o el que genera
`pipeline/convertir_gguf.py`; 467 MB). Con `HF_TOKEN` se baja solo de
`exdevutem/gabriela-mistral-neutts`. Sin él el servidor arranca igual, pero lo que contesta
el LLM queda escrito y sin voz.

### Desde GitHub Actions

`.github/workflows/imagen-docker.yml` hace el build y lo empuja a
`ghcr.io/exdevutem/gabriela-mistral` con el `GITHUB_TOKEN`, sin credenciales que
mantener. Corre de dos maneras:

- **Al empujar una etiqueta `v*`.** `git tag v0.1.0 && git push origin v0.1.0`
  publica `0.1.0`, `0.1` y `latest`.
- **A mano**, desde la pestaña *Actions*. Ahí se puede fijar el tag de
  llama.cpp, poner una etiqueta extra, o desmarcar *publicar* para sólo probar
  que el build pasa —que es lo que conviene hacer la primera vez, porque la
  imagen todavía no se ha construido nunca.

No corre en cada push: el stage de llama.cpp y la instalación de torch se van a
media hora larga, y el resultado sólo interesa cuando se va a desplegar.

**Hay que darle el busto.** `assets/gabriela.glb` no está en el repositorio y el
runner no puede generarlo: FLAME exige registro manual. Sin él, el workflow se
detiene en el primer paso con un mensaje que lo dice. Dos formas de
entregárselo, y se miran en este orden:

1. El secreto **`GABRIELA_GLB_URL`**, un enlace directo de descarga (el que
   responda con el binario, no con una página intermedia).
2. Un adjunto llamado **`gabriela.glb`** en una release del repositorio. La
   variable **`GABRIELA_GLB_RELEASE`** elige cuál; si está vacía se usa la
   última. Ojo con que el repositorio es público: un adjunto ahí es publicar el
   derivado de FLAME por separado, no sólo dentro de la imagen.

Junto a la imagen aparecerá una etiqueta **`buildcache`** en el paquete: es la
caché de capas del build, que se guarda en el registro y no en la de Actions
—sólo el stage de llama.cpp no cabe en los 10 GB por repositorio que da Actions—.
No se despliega, pero no la borres o el siguiente build recompila todo.

La primera vez, la imagen se sube como **privada**. Para que el nodo pueda
bajarla sin credenciales hay que marcarla pública en la página del paquete
(*Package settings → Change visibility*), o darle al contenedor un token de
lectura.

## Probar en local antes de subirlo

```bash
docker run --rm -p 8000:8000 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v gabriela-modelos:/modelos \
  -v "$PWD/assets/voz:/app/assets/voz:ro" \
  ghcr.io/exdevutem/gabriela-mistral:0.1.0
```

El primer arranque descarga 1,5 GB de NeuTTS y su codec (3,5 GB si además
levanta el modelo local) y tarda varios minutos. Los siguientes, unos 45 s, **si
`/modelos` es persistente**.

Los dos repos de la voz son *gated*: el contenedor necesita `-e HF_TOKEN=...` de
una cuenta que haya aceptado sus términos en la web, o el arranque se queda sin
voz.

## En Proxmox 9

Proxmox crea un LXC a partir de la imagen OCI, y eso cambia tres cosas respecto a
Docker:

- **`VOLUME /modelos` se ignora.** Hay que darle un mount point propio en la
  configuración del contenedor, de al menos **6 GB**. Sin él, cada reinicio
  vuelve a bajar los 3,3 GB de modelos.
- **`HEALTHCHECK` se ignora.** Si quieres vigilancia, apunta algo externo a
  `GET /` en el puerto 8000.
- **La voz de referencia** entra como otro mount point sobre `/app/assets/voz`.

Variables que conviene fijar en el contenedor:

| Variable | Por defecto | Para qué |
|---|---|---|
| `WHISPER_MODELO` | `openai/whisper-small` | `openai/whisper-base` pesa un tercio y se equivoca más. `openai/whisper-large-v3-turbo` acierta algo más y en un M5 con mps va a 0,5 s por audio, pero pesa ~1,6 GB y en CPU no está medido. |
| `WHISPER_DEVICE` | `auto` | `auto` elige mps si lo hay y cpu si no; en el cluster siempre cae en cpu. |
| `EMBEDDINGS_MODELO` | `paraphrase-multilingual-MiniLM-L12-v2` | El que elige la respuesta. |
| `UMBRAL` | `0.5` | Parecido mínimo con una frecuente; por debajo pregunta al LLM. |
| `LLM_GGUF` | `LiquidAI/LFM2.5-1.2B-Instruct-GGUF:LFM2.5-1.2B-Instruct-Q4_K_M.gguf` | El LLM que contesta lo que no es frecuente. Vacío lo apaga. |
| `SABER_UMBRAL` | `0.5` | Parecido mínimo con un documento del museo; por debajo dice «no te entendí». |
| `VIVO_GGUF` | `/modelos/neutts-nano-spanish-f16.gguf` | La voz en vivo, para lo que dice el LLM. |
| `RESPALDO_DIR` | `/modelos/respaldo` | Dónde se graba el «no te entendí». |
| `GEMINI_API_KEY` | vacío | Sólo con `VOZ_MOTOR=gemini`. |
| `GEMINI_TTS_MODELO` | `gemini-3.8-flash-lite-tts` | El TTS más barato. |
| `GEMINI_VOZ` | `Gacrux` | Voz prefabricada; también Sulafat o Vindemiatrix. |
| `GEMINI_ESTILO` | maestra chilena mayor, pausada | Cómo se le pide que hable. |
| `NEUTTS_DEVICE` | `cpu` en la imagen, `auto` fuera | `auto` elige mps si lo hay. |
| `NEUTTS_RMS` | `0.09` | Volumen de salida. Súbelo si la sala es ruidosa. |
| `HF_TOKEN` | vacío | **Obligatorio con `VOZ_MOTOR=neutts`** mientras falte algo por grabar: esa voz vive en repos *gated*. |
| `VOZ_MOTOR` | `neutts` | Quién graba las respuestas. `piper` usa la voz propia; `gemini`, una prefabricada (10 peticiones al día gratis). |
| `PIPER_MODELO` | `assets/voz/piper/es_419-gabriela-medium.onnx` | Con su `.onnx.json` al lado; entra con el montaje de `assets/voz`. |
| `FRECUENTES_DIR` | `/modelos/frecuentes` | Dónde se graban las respuestas de los badges. Con otro motor se le suma `-<motor>`. |

## Cuánta RAM y CPU asignarle

### RAM: **4 GB** con Groq, **8 GB** sin él

Medido, no estimado (huella física en un M2, que en Linux es equivalente).
Re-medido el 20 de septiembre de 2026, al cambiar F5-TTS por NeuTTS:

| Componente | En régimen | Pico |
|---|---|---|
| NeuTTS + codec cargados, con Python y FastAPI | 2,10 GB | **2,73 GB** al sintetizar |
| **Con `LLM_API_KEY`** | **~2,1 GB** | **~2,7 GB** |
| `llama-server`, 3B Q4 con `ctx 2048` | ~2,4 GB | ~2,4 GB |
| **Sin clave, todo local** | **~4,5 GB** | **~5,1 GB** |

**Desapareció el pico de arranque.** F5-TTS leía el checkpoint entero antes de
liberar lo que no necesitaba y llegaba a 4,21 GB; NeuTTS no pasa de 2,73 GB, y
su máximo es sintetizando, no cargando. Por eso el modo recomendado baja de 6 GB
a **4 GB**. **8 GB** siguen haciendo falta si levantas el modelo local, que
además mapea 2 GB de GGUF desde disco.

Con menos margen, el sistema mata el proceso de FastAPI a mitad de una síntesis:
ya pasó en la máquina de desarrollo, con 8 GB compartidos con el escritorio.

### CPU: **8 vCPU**, y aun así no será fluido

La síntesis es lo que manda: el texto llega de Groq en menos de un segundo y
luego NeuTTS tarda **1,45 veces el tiempo del audio que produce** (F5-TTS
tardaba 4,08). Se habla por frases, así que lo que cuenta es cuándo empieza a
sonar la primera, no el total.

**Re-medido con NeuTTS** (20 de septiembre de 2026, misma pregunta, dos corridas
contra el WebSocket): la muletilla suena en el acto, la **primera frase de
verdad a los 5,6-9,9 s** y **termina a los 14,8-20,2 s**. Con F5-TTS eran
25-31 s y 35-42 s.

> **La tabla de abajo se midió con F5-TTS.** Se deja como registro de por qué
> el diseño es el que es: hablar por frases y respuestas cortas siguen siendo
> lo que sostiene la latencia.

Medido end-to-end contra el WebSocket, en un M2 con todos los núcleos, sobre la
misma pregunta:

| | Primera palabra | Silencio entre frases | Termina |
|---|---|---|---|
| Como estaba al principio | 70 s | — | 85 s |
| Por frases, `nfe_step=16` | 51 s | 49 s | 120 s |
| Por frases + respuestas cortas, `nfe_step=16` | 47-54 s | 31-34 s | 96-101 s |
| **Lo mismo con `nfe_step=8`** (actual) | **25-31 s** | **ninguno** | **35-42 s** |

Con 8 pasos y respuestas de dos frases, la respuesta suele caber en un solo
bloque, así que además desaparece el silencio intermedio.

**`nfe_step` era la perilla de calidad de F5-TTS y ya no existe.** NeuTTS no
tiene pasos de difusión: genera en un paso autoregresivo y su calidad no se
negocia contra latencia. Lo que sí se hereda es que trozos más largos rinden
mejor (RTF 1,29 en una frase de 10 s contra 1,79 en una de 2 s), así que el tope
de `MAX_BYTES` en `voice.py` cambia latencia inicial por rendimiento total.

Donde sí se puede comprar calidad con tiempo es en lo **pre-grabado**, porque
ahí nadie espera: cada frase de las muletillas y de las respuestas frecuentes se
sintetiza hasta `NEUTTS_INTENTOS` veces con semilla distinta y se guarda la
mejor (`NEUTTS_ACEPTABLE` decide cuándo parar). Eso alarga el primer arranque
—ver abajo— y no toca la latencia de una respuesta en vivo, que sigue siendo de
una sola toma.

Tres cambios acumulados: hablar por frases en vez de esperar la respuesta
entera, ocho pasos de difusión en vez de dieciséis, y un tope de 90 tokens con
la persona ordenando brevedad. Ese último bajó la media de 2-4 bloques por
respuesta a 1,4.

El silencio entre frases no se cierra del todo: mientras la síntesis tarde más
que el audio que produce, la voz no alcanza a la reproducción. Lo tapan una
muletilla grabada que suena al instante y un indicador que dice en qué va.

Esas son cifras de un M2. Los Xeon de un ProLiant con iLO4 son sensiblemente más
lentos por núcleo, así que en el nodo hay que contar bastante más. Lo único que
queda por probar es **una GPU que sirva** (ver abajo): es lo único que cierra el
silencio de verdad.

Estos números salen de un M2; la parte del Xeon es **extrapolación, no medida**.
Para afinarlos hace falta la salida de `lscpu` del nodo y una medición real
contra el contenedor ya desplegado.

### El arranque también cuenta

El contenedor tarda unos **40 s en aceptar visitas**, y el **primer** arranque
sobre un `/modelos` vacío unos 9 minutos, porque además graba las 24 frases de
muletilla y las 68 de las respuestas frecuentes. Súmale lo que cueste repetir
las que salgan mal: cada repetición es otra síntesis de esa frase, y el tope son
`NEUTTS_INTENTOS` (6). El peor caso teórico es seis veces 9 minutos; lo normal
es bastante menos, porque sólo se repiten las frases que fallan.
Ese calentamiento no es opcional —sin él, la primera respuesta costaba **390 s**
en lugar de 51— así que no lo quites para que el arranque parezca más rápido.

Las muletillas se guardan en `/modelos/muletillas`: es otra razón para que ese
volumen sea persistente. Si cambias la voz de referencia, **bórralas**, o
Gabriela seguirá titubeando con la voz vieja.

En ese volumen, junto a los `.wav`, queda un `notas.json` con lo que puntuó cada
frase. Gracias a él los arranques siguientes no vuelven a revisar lo ya
revisado; borrándolo (sin borrar los `.wav`) se fuerza una revisión completa, y
se rehace sólo lo que esté mal. Los archivos grabados antes de que esto
existiera no tienen nota: el primer arranque con esta versión los revisa y
arregla los que suenen mal, sin que nadie entre a borrar nada.

### La GTX 750 del `pve0-exdev` no sirve para esto

Tres motivos, cualquiera de ellos bastaría:

- **VRAM.** Una GTX 750 tiene 1 o 2 GB. F5-TTS necesita ~2,75 GB en régimen y
  toca 4,2 GB al cargar. No cabe.
- **Driver.** El nodo usa `nouveau`, que no da CUDA. Haría falta el driver
  propietario, `nvidia-container-toolkit` y passthrough PCI al contenedor.
- **Arquitectura.** Es Maxwell (`sm_50`). PyTorch dejó de compilar para Maxwell
  en las ruedas CUDA 12.8 a partir de la 2.8, y CUDA 13 la elimina del todo: el
  soporte empieza en Turing (`sm_75`).

Por eso la imagen es CPU-only y `torch` viene del índice `+cpu`: así son ~500 MB
en vez de los ~7 GB de las ruedas con CUDA. Si algún día hay una GPU de Turing o
posterior con 6 GB o más, el cambio es el índice de torch, `NEUTTS_DEVICE=cuda` y
compilar llama.cpp con `-DGGML_CUDA=ON`.
