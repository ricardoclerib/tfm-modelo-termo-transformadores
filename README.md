# Modelo térmico de transformadores a partir de registros diarios de operación

Código, datos y resultados del Trabajo Fin de Máster *Análisis de datos
operativos para optimizar mantenimiento predictivo en subestaciones de
Manabí*.

Ricardo Eduardo Cleri Bravo\
Máster Universitario en Ingeniería Matemática y Computación\
Universidad Internacional de La Rioja, 2026

---

## Pregunta

Muchos transformadores de potencia se vigilan con rondas manuales que dejan,
cada día, unas pocas lecturas de temperatura, carga y ambiente. El trabajo
estudia qué información útil para el mantenimiento se puede sacar de ese
registro con el modelo térmico de la guía IEEE C57.91, y cuánto pesan en el
resultado las decisiones de análisis que se toman sobre un registro imperfecto.

## Datos

Los registros de este repositorio son **sintéticos**. Se generan a partir de
fuentes que se pueden citar y de supuestos declarados:

| Fuente | Qué aporta |
|---|---|
| Informes de pruebas eléctricas entregados oficialmente por la empresa distribuidora | Potencia ONAN/ONAF, año y volumen de aceite de tres transformadores de 69/13,8 kV |
| Open-Meteo, temperatura horaria (reanálisis ERA5) | Ambiente que alimenta la simulación |
| NASA POWER, temperatura media diaria (reanálisis MERRA-2) | Ambiente público que usa el análisis, distinto del de la simulación |
| Valores supuestos por el autor para unidades ONAN/ONAF de 65 °C de elevación | Parámetros térmicos que la placa no informa |

La simulación es horaria (2024 y 2025). Sobre ella se reproducen los defectos
de un libro de registro manual: lectura de ronda por la mañana, máximo diario
de la aguja de arrastre, redondeo al grado, días perdidos, horas de carga sin
anotar, celdas copiadas y un termómetro ambiente mal leído en una de las tres
subestaciones. En T1 y T2 se simula además un deterioro de la refrigeración
entre julio y octubre de 2025; T3 queda como testigo.

Los registros no contienen información de la empresa, de sus instalaciones ni
de su personal. Las unidades se llaman T1, T2 y T3 y las subestaciones S1, S2 y
S3.

## Modelo

$$
\theta_{aceite} = \theta_{amb} + \Delta\theta_R \left[ \frac{K^2 R + 1}{R + 1} \right]^n,
\qquad K = \frac{S}{S_R}
$$

con $n = 0{,}8$, el exponente de la guía para circulación natural del aire, y
$R = 3{,}2$, el dato del ejemplo de unidad autorrefrigerada del informe del
comité de protección por relés del IEEE (1999), adoptado como valor genérico
porque no se dispone del de cada máquina. Fijada $S_R$, el modelo es lineal en
$\Delta\theta_R$ (mínimos cuadrados, solución cerrada); $S_R$ se recorre en una
rejilla de 271 valores entre 0,30 y 3,00 veces la placa y se elige por el error
absoluto medio. Elegirla por el error cuadrático da 1,09, 0,97 y 0,95 en lugar
de 1,08, 0,99 y 0,92, dentro de los mismos intervalos.

La simulación horaria mantiene, con los ventiladores en marcha, la elevación
del aceite de la etapa ONAN y no tiene histéresis en su arranque; afecta a 33,
3 y 11 horas en dos años. La vigilancia con el termómetro supone que su error
no cambia entre años: hay que recalibrar si cambian el operador, el
instrumento o la hora de la ronda.

## Resultados principales

| | T1 | T2 | T3 |
|---|---|---|---|
| $\Delta\theta_R$ identificado / simulado (°C) | 48,9 / 52 | 44,9 / 50 | 49,8 / 54 |
| $S_R$ libre (p.u.) e intervalo | 1,08 (0,97–1,20) | 0,99 (0,91–1,07) | 0,92 (0,85–1,05) |
| Error absoluto medio, primer semestre 2025 (°C) | 1,63 | 1,41 | 1,31 |
| Días hasta la primera alerta de la falla | 51 | 17 | sin falla |

Usar la carga media en lugar de la máxima, o la placa ONAF en lugar de la ONAN,
basta para que las tres máquinas parezcan no corresponder a su placa. Las dos
decisiones actúan igual: reescalan la carga en torno a un 20 %, y la potencia
estimada se reescala con ella (con la ONAF, exactamente la de referencia entre
1,25).

La pendiente del residuo frente al ambiente se descompone en tres sumandos con
la simulación horaria. Con la media pública queda cerca de cero en T2 y T3
porque el error del ambiente (−0,42 a −0,50) y el desajuste con la carga (0,42
a 0,56) se compensan; en T1 sale 0,25, con un intervalo de 0,03 a 0,46. Una
pendiente cercana a cero no certifica, por tanto, un buen ambiente; una por
debajo de −0,5 sí descarta la variable.

La concordancia de $S_R$ con la placa depende de $R$. Con el $R$ con que se
simuló cada máquina (4,5, 5,0 y 4,0), $S_R$ sale en 1,29, 1,24 y 1,03 y solo T3
concuerda; con datos sin ningún defecto ocurre lo mismo. La simulación horaria
muestra la causa: el máximo del aceite integra el ambiente de las horas previas,
que queda entre 1,4 y 2,1 °C por encima de la media diaria, y el modelo, sin
término independiente, reparte esa diferencia entre $\Delta\theta_R$ y $S_R$.
Con el ambiente y la carga filtrados con la constante de tiempo se recuperan
exactamente los valores simulados. Con lecturas diarias, la potencia nominal no
se puede separar de $R$ ni de ese desfase del ambiente, así que la concordancia
es una comprobación de coherencia con la placa y no una medida de la potencia.
La predicción apenas cambia con $R$.

## Robustez

Todo el proceso se repite con 200 semillas. Las simulaciones 1 a 100 sirven
para elegir la regla de alerta (umbral k y lecturas seguidas) con un criterio
fijado de antemano; las 101 a 200, que no intervienen en la elección, miden
con qué frecuencia se repite cada resultado.

| En 100 simulaciones de evaluación | T1 | T2 | T3 |
|---|---|---|---|
| Potencia concordante con la placa | 76 % | 94 % | 98 % |
| Días hasta la alerta, mediana (p10–p90) | 53 (42–77) | 24 (19–31) | sin falla |
| Días de 2025 en que una alerta cuenta como falsa | 252 | 252 | 365 |
| Simulaciones con alguna falsa alarma (Wilson 95 %) | 14 % (8,5–22,1) | 10 % (5,5–17,4) | 6 % (2,8–12,5) |
| Potencia concordante con el $R$ simulado | 2 % | 4 % | 53 % |
| Días hasta la alerta con el registro de la otra máquina, mediana | 23 | 58 | sin falla |
| Simulaciones con alguna falsa alarma, residuo del ajuste lineal | 27 % | 22 % | 13 % |

El registro de la otra máquina es el de T2 para T1 y el de T1 para T2: el
intercambio conserva la máquina, la carga y el clima, y muestra que el mes de
diferencia en la detección se debe al registro. Frente al ajuste lineal, la
diferencia en falsas alarmas es significativa por pares (McNemar exacta,
p = 0,002, 0,002 y 0,039), pero en parte la garantiza el diseño, porque los
datos siguen la forma funcional de la guía. Todas las simulaciones
comparten el clima, el perfil de carga, los parámetros térmicos, los defectos y
la falla; la robustez se mide frente al azar dentro de ese escenario.

Regla adoptada: media de las 7 últimas lecturas del residuo por encima de la
media de 2024 más 3 desviaciones durante 5 lecturas seguidas.

## Contenido

```
generar_datos.py      generador de los registros
analisis_TFM.py       análisis completo y figuras
clima/                las dos series climáticas públicas, sin modificar
datos/                T1.csv, T2.csv, T3.csv: registros diarios
                      T1_verdad.csv ...: valores verdaderos de cada día
                      generacion.json: resumen de la generación
resultados/           resultados.json (simulación de referencia) y
                      robustez.json (200 simulaciones)
figuras/              figuras de los capítulos 3 y 4
referencias/          bibliografía en BibTeX y RIS
```

El diccionario de columnas está en el Anexo B de la memoria.

## Ejecución

Requiere Python 3.12 o posterior.

```
pip install -r requirements.txt
python generar_datos.py
python analisis_TFM.py --robustez
```

El generador usa una semilla fija, así que produce exactamente los archivos
publicados. Sin `--robustez` el análisis se limita a la simulación de
referencia y tarda unos segundos; con la opción añade las 200 simulaciones y
tarda unos dos minutos.

## Licencia

El código se publica con licencia MIT, y los registros generados, los
resultados y las figuras con licencia CC BY 4.0: pueden copiarse, ejecutarse,
redistribuirse y adaptarse citando al autor y el Trabajo Fin de Máster. Las
series climáticas pertenecen a sus proveedores (Open-Meteo, CC BY 4.0; NASA
POWER, CC BY 4.0) y se citan en la memoria, que no forma parte del
repositorio. Detalles en el archivo LICENSE.
