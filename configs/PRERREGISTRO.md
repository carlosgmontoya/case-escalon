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

### Enmienda 1 — 11-12-2026 (después de ver solo la figura de viabilidad)

**Resultado de la fase 1:** el criterio se cumple formalmente (IC excluye el 0 en
EDA, HR, PA y BL al inicio; no en SKT). Pero el criterio era demasiado permisivo:
el pico se elige como el máximo de 240 instantes y luego se mira el IC en ese
instante, lo que da falsos positivos. Se corrige abajo con un control con
instantes al azar.

**Lo que mostró la figura:** (a) una respuesta rápida y transitoria al cambio de
pantalla, del mismo signo al inicio y al final del vídeo (HR sube, BL y PA bajan);
(b) cambios lentos que dependen del contenido de cada vídeo; (c) el *arousal* salta
y queda plano al final del vídeo (el joystick vuelve al centro: artefacto).

**Cambios de alcance:**
- Solo se modelan las tres señales del PPG: **HR, PA y BL**. Se excluyen la EDA
  (respuesta pequeña, dominada por el contenido), SKT (sin respuesta en 2 min) y el
  *arousal* (artefacto del joystick al final del vídeo).
- Ventana: −30 a +60 s; línea base −30 a 0 s; ajuste de modelos de −10 a +60 s.
- Se añade la envolvente del EMG del trapecio (banda 20–450 Hz, rectificado,
  paso bajo 1 Hz) como control de movimiento.

**Parte A — controles (`scripts/controles.py`):**
1. *Instantes al azar:* 1000 repeticiones con un pseudoescalón al azar dentro de
   cada pantalla azul (donde cabe la ventana entera sin tocar ningún vídeo).
   Respuesta significativa si su máximo |media| en 0–60 s supera el percentil 95
   de los máximos al azar (p con corrección +1). Semilla 2027.
2. *Movimiento:* respuesta por evento (EMG y HR: 0–5 s; BL: 3–8 s; PA: 5–15 s).
   Spearman EMG–señal dentro de cada sujeto con todos sus eventos; Wilcoxon de las
   30 rho frente a 0. Sensibilidad: curvas solo con eventos de EMG por debajo de la
   mediana del sujeto.
   **Regla:** si la rho es significativa (p < 0,05) y la respuesta desaparece en los
   eventos de EMG bajo, esa señal se declara contaminada por movimiento y no se
   interpreta su rama transitoria.

**Parte B — modelos (`scripts/modelos_escalon.py`):**
Entrada u(t) = 1 en el vídeo y 0 en la pantalla azul. Por sujeto, media de sus 8
inicios y 8 finales, ajustados a la vez por mínimos cuadrados (varios puntos de
partida). Retardo θ común a las ramas.
- **M1** lineal de primer orden: K_s/(τ3·s+1).
- **M2** lineal de dos ramas: K_t·s/((τ1·s+1)(τ2·s+1)) + K_s/(τ3·s+1); la rama
  transitoria cambia de signo al final del vídeo.
- **M3** no lineal de dos ramas: igual que M2, pero la rama transitoria recibe
  |du/dt| y responde con el mismo signo al inicio y al final.
Límites: θ ∈ [0, 10] s; τ1 ∈ [0,5, 40] s; τ2 = r·τ1, r ∈ [0,05, 0,9];
τ3 ∈ [0,5, 60] s.

**Contrastes (por señal, Wilcoxon sobre los 30 sujetos):**
- No linealidad: ΔBIC = BIC(M2) − BIC(M3) frente a 0.
- Necesidad de la rama transitoria: BIC(M1) − min(BIC(M2), BIC(M3)) frente a 0.
- Existencia de rama sostenida: K_s del mejor modelo de dos ramas frente a 0.
Se informan medianas de θ, τ1, τ2, τ3 y R². τ1 y τ2 pueden estar poco
identificados por separado; se interpretarán con cautela.

**Limitaciones declaradas:** los BIC usan muestras autocorrelacionadas (se
interpretan como comparación relativa, no absoluta); los cambios de contenido
dentro del vídeo no se modelan.

**Pendiente (enmienda 2, si procede):** comparación de K_t y K_s entre categorías
de vídeo.
