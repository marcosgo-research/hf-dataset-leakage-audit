# Plan de escritura: auditoría de fugas train/test en el Hub de Hugging Face

## Decisiones del usuario (9-dic-2026)

- **Idioma:** inglés.
- **Lugar:** arXiv, categorías cs.CL (principal) y cs.LG.
- **Autoría:** Marcos Elías Gómez Osorio, con su correo. Sin línea de afiliación ("investigador
  independiente" se quita a petición del usuario).

## Intención

Dar a quien usa o mantiene un benchmark de clasificación de texto una forma de saber, sin reentrenar
nada, cuánto distorsiona una fuga train/test la puntuación publicada. Se entregan tres cosas: el
inventario de fugas de 306 conjuntos del Hub, una regla que predice la distorsión y la medida de cuánto
se cumple esa regla según el protocolo de evaluación.

## Lector concreto

Un mantenedor de un benchmark de embeddings, como MTEB, o un autor que publica resultados en un
conjunto del Hub. Sabe qué es un split, un probe lineal y MinHash. No sabe cuántos conjuntos del Hub
tienen fugas, ni que una fuga puede bajar la puntuación, ni que el protocolo few-shot de MTEB lo
protege en gran parte.

Lo que ya cree, y puede estar equivocado:

1. "Una fuga siempre infla la puntuación." Es falso cuando la copia lleva otra etiqueta.
2. "La tasa de fuga mide la inflación." Es falso: depende del tipo de fuga y de cuánto memoriza el
   clasificador.

## Afirmación central (una frase)

En 306 conjuntos de clasificación del Hub, 240 tienen ítems de test copiados en train (49 por encima
del 10%). La distorsión que eso causa se predice con la auditoría sola, Δ ≈ m·[f_es·(1−acc_clean) −
f_ec·acc_clean], donde m vale ≈1 para un memorizador (1-NN), ≈0.5 para un probe lineal entrenado con
todo el train y ≈0.1 para el protocolo few-shot de MTEB. Por eso las puntuaciones de MTEB están casi
protegidas y las evaluaciones con todo el train no.

**Ajustada tras la revisión de Fable (10-dic-2026):** la tasa de fuga explica ~11% de la varianza de Δ y la regla tipada ~79% (1-NN y LR, 99 conjuntos con ≥100 ítems limpios). m ≈ 1.05 (1-NN), 0.75 (LR; 0.48 sin symptom-disease), 0.51 (few-shot; 0.16 sin symptom-disease). Los casi-duplicados cuentan como copias para 1-NN (0.94). Reentrenar sin copias muestra que la parte limpia no es una puntuación sin copias (selección). En MTEB, el few-shot cambia ≤2.2 puntos al quitar las copias.

## Discurso y tono

Neutral, académico y en voz impersonal o "we" impersonal, según la costumbre de cs.CL. Cada cifra va
con su intervalo y con el archivo de resultados del que sale. Sin guiones largos, sin adjetivos de
importancia y sin los patrones de la sección 5 de buena-escritura. Los resultados nulos se reportan
como tales: los casi-duplicados no inflan a BERT-mini, y el few-shot apenas se infla.

## Estructura (unas 8 páginas más el apéndice)

1. **Introducción.** Abre con una cifra: en 20 Newsgroups del Hub, el 99.9% del test está en train
   y un probe lineal gana 89 puntos por ello. Siguen la brecha (tasa de fuga ≠ inflación), la regla
   y las contribuciones.
2. **Trabajo relacionado.** Solapamiento en benchmarks (Barz y Denzler 2019; Elangovan et al. 2023),
   contaminación de LLM y deduplicación (Lee et al. 2022), y dónde está el borde: nadie hizo una
   auditoría del corpus completo con tipos de fuga validada causalmente.
3. **Método.**
   - Auditoría: normalización, hash exacto, MinHash LSH sobre 5-gramas de caracteres con verificación
     de Jaccard, tipos es, ec, ns y nc, y el control positivo de recall.
   - Catálogo de 306 conjuntos.
   - La regla y su derivación de dos líneas.
4. **El inventario.** Distribución de la tasa de fuga, conjuntos al ~100%, subconjunto MTEB (36 de 90
   por encima del 1%) y las causas de los ec: ruido de etiqueta frente a datos multi-etiqueta
   aplanados (medical_abstracts) y pares mínimos construidos a propósito (CoLA, this-is-not).
5. **¿La regla predice la distorsión?**
   - Modelos publicados reevaluados (piloto).
   - Prueba causal con BERT-mini.
   - Probe de embeddings en 101 conjuntos: m por protocolo con IC bootstrap, término de selección
     (dedup estricto) y puntuación sin copias de los conjuntos al ~100%.
6. **Discusión y recomendaciones.** Qué hacer al publicar un conjunto o una puntuación: reportar
   f_es y f_ec y la exactitud en la parte limpia. Límites: recall en textos cortos, muestra de 2000,
   un solo encoder y duplicados naturales (frases hechas).
7. **Conclusión** corta, que diga qué queda abierto.
8. **Apéndice.** Tabla de los conjuntos con más fuga, detalles del catálogo y reproducibilidad.

## Figuras

1. Distribución acumulada de la tasa de fuga en los 306 conjuntos, separada por tipo y con MTEB
   resaltado.
2. Regla frente a inflación medida, un panel por protocolo (1-NN, LR y few-shot), con la recta m·x.
3. Inflación con copias frente a sin copias (dedup estricto): el término de selección.
4. Tabla: los 15 conjuntos con más fuga, con sus fracciones por tipo y su inflación por protocolo.

## Reglas de calidad

- Cada cifra sale de `results/` y la revisión final la verifica.
- Toda cita se lee antes de citarla (orx-lit-review).
- Último paso: revisión total con Claude Fable 5.2 (esfuerzo xhigh), aplicar lo correcto e informar
  al usuario.
- Copia final (PDF y fuentes) en `the repository root (paper.tex, paper.pdf)`.
