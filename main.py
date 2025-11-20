import pandas as pd
import numpy as np

# --- 1. CONFIGURACIÓN Y CARGA DE DATOS ---

# Eliminamos las rutas absolutas '/workspace/' y usamos rutas relativas (solo el nombre del archivo)
# Se asume que los archivos CSV están en el mismo directorio que este script.
VENTAS_FILE = 'sales.csv'
SATISFACCION_FILE = 'satisfaction.csv'
INVENTARIO_FILE = 'inventories.csv'

# Carga de datos
try:
    ventas = pd.read_csv(VENTAS_FILE)
    satisfaccion = pd.read_csv(SATISFACCION_FILE)
    inventario = pd.read_csv(INVENTARIO_FILE)
except FileNotFoundError:
    print("ERROR: Asegúrate de que los archivos CSV estén en la misma carpeta que este script.")
    # El código continuará, pero fallará si los DataFrames están vacíos.

# Limpieza: Eliminamos filas con valores nulos (NaN) y reasignamos
ventas = ventas.dropna()
satisfaccion = satisfaccion.dropna()
inventario = inventario.dropna()

print("--- DATOS CARGADOS Y LIMPIOS ---")
ventas.info()
print("-" * 50)


# --- 2. ANÁLISIS DE PANDAS (EXPLORACIÓN Y AGREGACIÓN) ---

# 2.1. Cálculo de Ingresos Totales por transacción
ventas['ingresos_totales'] = ventas['Cantidad_Vendida'] * ventas['Precio_Unitario']

# 2.2. Resumen Estadístico de Ventas
print("\n--- RESUMEN ESTADÍSTICO DE VENTAS ---")
print(ventas.describe())
print("-" * 50)

# 2.3. Ventas Totales por Tienda y Producto (Pivot)
ventas_totales_pivot = ventas.pivot_table(
    values='Cantidad_Vendida',
    index = 'ID_Tienda',
    columns = 'Producto',
    aggfunc = 'sum',
    fill_value = 0,
    margins = True
)
print("\n--- VENTAS TOTALES POR TIENDA Y PRODUCTO ---")
print(ventas_totales_pivot)

# 2.4. Ingresos Totales por Tienda (Pivot)
ingresos_totales_pivot = ventas.pivot_table(
    values='ingresos_totales',
    index = 'ID_Tienda',
    aggfunc = 'sum',
    fill_value = 0,
    margins = True
)
print("\n--- INGRESOS TOTALES POR TIENDA ---")
print(ingresos_totales_pivot)

# 2.5. Groupby simple: Ventas Totales por Tienda
ventas_tienda_simple = ventas.groupby(['ID_Tienda'])['Cantidad_Vendida'].sum()
print("\n--- VENTAS TOTALES AGRUPADAS POR TIENDA ---")
print(ventas_tienda_simple)


# --- 3. ANÁLISIS DE INVENTARIOS Y ROTACIÓN (CRÍTICOS) ---

# 3.1. Agregar Ventas Totales (Usando GROUPBY para la rotación)
ventas_agregadas = ventas.groupby(['ID_Tienda', 'Producto'])['Cantidad_Vendida'].sum().reset_index()
ventas_agregadas = ventas_agregadas.rename(columns={'Cantidad_Vendida': 'Ventas_Totales'})

# 3.2. Merge de Ventas Agregadas con Inventario (Unión robusta)
df_analisis_inventario = inventario.merge(
    ventas_agregadas,
    on=['ID_Tienda', 'Producto'],
    how='left'
).fillna({'Ventas_Totales': 0})

# 3.3. Cálculo de Rotación (Operación Matemática)
# Rotación (%) = (Ventas Totales / Stock Disponible) * 100
df_analisis_inventario['Rotacion_Inventario'] = (
    df_analisis_inventario['Ventas_Totales'] / df_analisis_inventario['Stock_Disponible']
) * 100

# 3.4. Filtrar Tiendas con Inventario Crítico (< 10%) (Filtros Pandas)
condicion_critica = (df_analisis_inventario['Rotacion_Inventario'] < 10)
tiendas_criticas = df_analisis_inventario[condicion_critica]

print("\n--- 3.4 TIENDAS CON ROTACIÓN CRÍTICA (< 10%) ---")
print(tiendas_criticas[['ID_Tienda', 'Producto', 'Rotacion_Inventario']])
print("-" * 50)


# --- 4. ANÁLISIS DE SATISFACCIÓN DEL CLIENTE ---

# 4.1. Merge de Ventas Totales (por tienda) con Satisfacción
ventas_por_tienda = ventas.groupby(['ID_Tienda'])['Cantidad_Vendida'].sum().reset_index()

df_satisfaccion_analisis = ventas_por_tienda.merge(
    satisfaccion, 
    on='ID_Tienda', 
    how='left'
)

# 4.2. Filtrar tiendas con Satisfacción Baja (< 60%)
condicion_baja_satisfaccion = (df_satisfaccion_analisis['Satisfacción_Promedio'] < 60)
tiendas_conflictivas = df_satisfaccion_analisis[condicion_baja_satisfaccion]

print("\n--- 4.2 TIENDAS CON SATISFACCIÓN BAJA (< 60%) ---")
print(tiendas_conflictivas[['ID_Tienda', 'Cantidad_Vendida', 'Satisfacción_Promedio']])
print("-" * 50)


# --- 5. CÁLCULOS Y SIMULACIÓN CON NUMPY ---

# 5.1. Preparación de datos (Conversión a array)
array_ventas = ventas['Cantidad_Vendida'].to_numpy()

# 5.2. Cálculos Estadísticos (Mediana y Desviación Estándar)
mediana = np.median(array_ventas)
desviacion = array_ventas.std()

print(f"\n5.2 Mediana de Ventas (Unidades): {mediana:.2f}")
print(f"Desviación Estándar de Ventas (Unidades): {desviacion:.2f}")

# 5.3. Simulación de Proyecciones de Ventas (Requisito: Seed)
np.random.seed(42) # Semilla para asegurar la reproducibilidad

media_historica = array_ventas.mean()

proyecciones_futuras = np.random.normal(
    loc=media_historica,  # Centro (media) de la distribución
    scale=desviacion,     # Dispersión (desviación estándar)
    size=10               # 10 periodos simulados
)

print("\n5.3 PROYECCIONES DE VENTAS FUTURAS (Simulación)")
print("Array simulado (10 periodos):", proyecciones_futuras)
print(f"Venta Promedio Proyectada: {proyecciones_futuras.mean():.2f}")