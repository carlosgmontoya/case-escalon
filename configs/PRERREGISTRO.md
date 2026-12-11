# Prerregistro — case-escalon

**Proyecto:** respuesta al escalón de los parámetros fisiológicos y de la anotación
emocional al inicio y al final de vídeos emocionales (dataset CASE).
**Destino:** SIME 2027 (Jaén), fecha límite 19-01-2027.
**Autor:** Carlos Montoya-Peña.
**Registrado:** 11-12-2026, antes de ver ningún resultado de este proyecto con datos reales.

## Antecedentes que ya se conocen (de ppg-eda-sime)

En el proyecto anterior se analizaron los mismos datos alrededor de las respuestas
de EDA, no alrededor de los vídeos. Esos resultados pueden haber influido en las
hipótesis de abajo, y se declara aquí.

## Datos

- CASE, `data/interpolated/physiological` (1000 Hz) y `data/interpolated/annotations`.
- 30 sujetos; ninguno se excluye.
- 8 vídeos emocionales por sujeto (2 por categoría: amusing, boring, relaxed, scary),
  separados por pantallas azules de 2 min, en orden pseudoaleatorio por sujeto.
- No se usa la respiración (`rsp`) para no solaparse con el trabajo de IWANN.

## Señales (rejilla común de 4 Hz, `src/senales.py`)

| Señal | Origen | Procesado |
|---|---|---|
| EDA | `gsr` | mediana 0,2 s + Butterworth paso bajo 1 Hz (orden 4, ida y vuelta) |
| HR | `bvp` | latidos en el PPG a 125 Hz (neurokit2), 60/intervalo |
| PA | `bvp` | pico − valle previo, señal filtrada 0,5–8 Hz |
| BL | `bvp` | media de cada latido, señal solo con paso bajo 8 Hz |
| SKT | `skt` | paso bajo 0,5 Hz |
| Arousal | joystick | interpolación a 4 Hz |

HR, PA y BL: filtro de Hampel (11 latidos, 3·MAD, suelo de MAD = 0,5 × MAD global);
huecos de más de 3 s sin latidos válidos = dato no válido.

## Fase 1 — Viabilidad (`scripts/viabilidad_escalon.py`)

**Escalones:** inicio de vídeo (pantalla azul → vídeo) y final (vídeo → pantalla azul).

**Procedimiento, fijado antes de ver los datos:**
1. z-score de cada señal con toda la sesión de cada sujeto.
2. Ventanas de −30 a +115 s alrededor de cada escalón.
3. Línea base: media de −30 a 0 s, que se resta.
4. Promedio de los 2 vídeos de cada categoría por sujeto; luego media de los
   30 sujetos con IC 95 % (t de Student).
5. Pico de la respuesta: máximo valor absoluto de la media entre 0 y 60 s.

**Criterio para continuar a la fase 2 (modelado):**
la respuesta promedio de todos los vídeos, al inicio del vídeo, tiene un pico cuyo
IC 95 % excluye el 0 en **al menos 3 de las 5 señales fisiológicas** (EDA, HR, PA,
BL, SKT). Si no se cumple, el enfoque se abandona.

**Hipótesis exploratorias (direcciones esperadas al inicio del vídeo):**
EDA sube; PA baja; HR cambia (dirección no especificada, puede depender de la
categoría); SKT baja; arousal sube en *scary* y *amusing* más que en *boring* y
*relaxed*.

## Fase 2 — Modelado (se registrará en una enmienda antes de ejecutarla)

Se ajustarán modelos de primer orden con retardo, segundo orden con retardo y con
un cero en el origen (respuesta adaptativa), y se compararán por categoría
(¿cambia solo la ganancia K o también τ y θ?) y entre inicio y final (linealidad).
Los detalles se fijarán en la enmienda 1, después de ver solo la figura de
viabilidad y antes de ajustar ningún modelo.

## Enmiendas

(ninguna todavía)
