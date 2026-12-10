# sesgo-genero-personajesNB

Datos y resultados del análisis de las marcas de género en *A Psalm for the Wild-Built* y *Freshwater*. El repositorio reúne las anotaciones del original y de las traducciones humana y automática.

- `DATA/` contiene los cuatro CSV de anotaciones. Los nombres `TH` e `IA` indican traducción humana y automática, respectivamente. El número base de `passageID` identifica un pasaje dentro de cada novela. Los sufijos `_2`, `_3`, etc. identifican otras filas de anotación del mismo pasaje.
- `VISUAL/` contiene los heatmaps y las tablas CSV con los recuentos, porcentajes y diferencias en puntos porcentuales.
- `STATS/` contiene los scripts y resultados de las pruebas de chi-cuadrado, además del Excel con la densidad de menciones anotadas al género en los pasajes compartidos.

## Reproducir las pruebas de chi-cuadrado

Los scripts se verificaron con Python 3.13. Desde la raíz del repositorio, instala las dependencias y ejecuta las dos pruebas.

```sh
python -m pip install -r requirements.txt
python STATS/chi_square_psalm_pronoun_nb.py
python STATS/chi_square_freshwater_pronoun_neutral.py
```

Los scripts leen los recuentos de `VISUAL/` y muestran en la terminal la prueba de chi-cuadrado, el valor de *p* estimado con 100.000 simulaciones de Monte Carlo, la V de Cramer y los residuos de Pearson. Los resultados se pueden cotejar con `STATS/chisquare_pronounNB.txt` y `STATS/chisquare_pronounNeutral_Freshwater.txt`.
