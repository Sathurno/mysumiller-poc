# Diccionario de características

El catálogo procesado conserva los 17 campos recibidos. Las variables derivadas se añaden sin borrar las columnas fuente.

| Campo | Tratamiento previsto |
|---|---|
| `WineID` | Clave para unir y recomendar; no se introduce como magnitud numérica. |
| `WineName` | Texto categórico, con cardinalidad controlada durante el ajuste. |
| `Type` | Categoría del vino; también se calcula la preferencia histórica del usuario por tipo. |
| `Elaborate` | Descripción categórica del método/elaboración. |
| `Grapes` | Lista original serializada; se deriva `GrapesTokens` para codificación multietiqueta y `GrapeCount`. |
| `Harmonize` | Lista original serializada; se deriva `HarmonizeTokens` para codificación multietiqueta. |
| `ABV` | Graduación alcohólica numérica. |
| `Body` | Categoría de cuerpo; se calcula la preferencia histórica por cuerpo. |
| `Acidity` | Categoría de acidez; se calcula la preferencia histórica por acidez. |
| `Code` | Código de procedencia, tratado como categoría. |
| `Country` | País, tratado como categoría y usado para resumir preferencia histórica. |
| `RegionID` | Clave de región; se prueba como categoría con cardinalidad controlada, no como cantidad. |
| `RegionName` | Nombre de región como categoría. |
| `WineryID` | Clave de bodega; se prueba como categoría con cardinalidad controlada, no como cantidad. |
| `WineryName` | Nombre de bodega como categoría de cardinalidad controlada. |
| `Website` | Metadato categórico; se prueba con cardinalidad acotada. |
| `Vintages` | Lista original serializada; se derivan `VintagesTokens` para codificación multietiqueta, `VintageCount` y `HasNonVintage`. |

Las valoraciones aportan `Rating` como objetivo, `Vintage` como contexto y `Date` para construir particiones y perfiles históricos. `RatingID`, `UserID` y `WineID` se conservan para trazabilidad, pero no se usan como predictores numéricos. Los perfiles incluyen historial previo del usuario, agregados previos del vino y preferencias previas por acidez, cuerpo, tipo y país. Ningún rating del mismo día ni posterior al objetivo entra en esos agregados.

Se conservan todos los ratings de cada usuario seleccionado, pero los agregados históricos de cada vino solo incluyen valoraciones de esa muestra de usuarios, no las del conjunto completo.

Los codificadores se ajustan solo con train. Los nombres de alta cardinalidad se agrupan mediante límites de categorías en cada pipeline; el diccionario no implica que se eliminen del dataset procesado.
