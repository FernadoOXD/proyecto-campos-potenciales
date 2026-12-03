# Navegación Autónoma mediante Campos Potenciales ($U(x,y)$)

Simulador numérico en Python desarrollado para el **Proyecto Final de Cálculo Vectorial** (Ingeniería en Tecnologías de la Información e Innovación Digital — **Universidad Politécnica de Chiapas**).

El sistema modela un entorno bidimensional mediante una superficie de potencial artificial $U(x,y)$ donde el destino actúa como un mínimo global de atracción y los obstáculos se representan como máximos locales gaussianos de repulsión. Todo el motor matemático está implementado **desde cero** utilizando únicamente `numpy` y `matplotlib` (con `sympy` reservado exclusivamente para auditoría simbólica), sin emplear funciones de diferenciación automática ni optimizadores externos.

---

## Tabla de Contenidos

1. [Modelo Matemático Implementado](#modelo-matemático-implementado)
2. [Arquitectura y Estructura del Repositorio](#arquitectura-y-estructura-del-repositorio)
3. [Requisitos e Instalación](#requisitos-e-instalación)
4. [Instrucciones de Ejecución](#instrucciones-de-ejecución)
5. [Parámetros Configurables para Defensa en Vivo](#parámetros-configurables-para-defensa-en-vivo)
6. [Salidas Generadas](#salidas-generadas)
7. [Equipo de Desarrollo](#equipo-de-desarrollo)

---

## Modelo Matemático Implementado

La superficie de potencial $U(x,y)$ combina un pozo parabólico de atracción hacia la meta $(x_g, y_g)$ con $m$ campanas gaussianas de repulsión centradas en cada obstáculo $(x_{o,i}, y_{o,i})$:

$$U(x,y) = \frac{1}{2}k_a\left[(x - x_g)^2 + (y - y_g)^2\right] + \sum_{i=1}^{m} A_i \exp\left(-\frac{(x - x_{o,i})^2 + (y - y_{o,i})^2}{2\sigma_i^2}\right)$$

### Métodos Numéricos Implementados desde Cero (`calculo_vectorial.py`)

* **Derivadas parciales por diferencias finitas centradas:**
  $$\frac{\partial U}{\partial x} \approx \frac{U(x+h, y) - U(x-h, y)}{2h}, \qquad \frac{\partial U}{\partial y} \approx \frac{U(x, y+h) - U(x, y-h)}{2h}$$
* **Vector gradiente:** $\nabla U(x,y) = \left[\frac{\partial U}{\partial x},\; \frac{\partial U}{\partial y}\right]^T$.
* **Derivada direccional con validación de excepciones:** Normaliza $u = \frac{v}{\|v\|}$ (lanzando `ValueError` si $\|v\| = 0$) y evalúa $D_u U(P) = \nabla U(P) \cdot u$.
* **Verificación computacional del teorema fundamental:** Comprueba empíricamente mediante muestreo aleatorio que $-\|\nabla U\| \le D_u U \le \|\nabla U\|$.
* **Sensores direccionales virtuales:** Evalúa $D_u U$ en $36$ direcciones distribuidas en $360^\circ$ alrededor del agente autónomo para confirmar que la dirección de máximo descenso coincide con $-\nabla U / \|\nabla U\|$.
* **Descenso del Gradiente iterativo:** Actualiza la posición del agente mediante $P_{k+1} = P_k - \alpha \nabla U(P_k)$ hasta cumplir $\|\nabla U(P_k)\| < \text{tol}$ o alcanzar el límite máximo de iteraciones.

---

## Arquitectura y Estructura del Repositorio

```text
proyecto-campos-potenciales/
├── calculo_vectorial.py       # Motor matemático puro: diferencias finitas, gradiente, D_u U y descenso
├── graficas.py                # Visualización científica: exportación automática a 300 dpi (PNG y PDF)
├── main.py                    # Orquestador principal, validación en consola y parámetros en vivo
├── verificacion_sympy.py      # Auditoría simbólica exacta con SymPy y cálculo de error relativo
├── requirements.txt           # Dependencias permitidas (numpy, matplotlib, sympy)
├── AGENTS.md                  # Reglas de arquitectura y restricciones matemáticas del proyecto
├── README.md                  # Documentación técnica y guía de ejecución
├── reporte_final.pdf          # Artículo técnico compilado en formato de revista
└── latex/                     # Código fuente en LaTeX del artículo técnico
    ├── reporte_final.tex      # Manuscrito principal basado en la plantilla oficial del curso
    ├── bibliografia.bib       # Referencias bibliográficas en formato BibTeX
    └── figuras/               # Imágenes exportadas por Python a 300 dpi y fotografías de autores
        ├── fig1_superficie_3d.png
        ├── fig1_superficie_3d.pdf
        ├── fig2_contorno_2d.png
        ├── fig2_contorno_2d.pdf
        ├── fig3_convergencia.png
        └── fig3_convergencia.pdf
```

---

## Requisitos e Instalación

* **Python:** Versión `3.10` o superior.
* **Bibliotecas científicas:** `numpy`, `matplotlib` y `sympy`.

### Pasos de instalación

1. **Clonar el repositorio e ingresar al directorio:**
   ```bash
   git clone https://github.com/FernadoOXD/proyecto-campos-potenciales.git
   cd proyecto-campos-potenciales
   ```

2. **Crear y activar un entorno virtual (recomendado):**
   * En Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   * En Linux / macOS:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Instrucciones de Ejecución

### 1. Ejecutar el simulador principal y generar figuras
```bash
python main.py
```
Este comando realiza automáticamente:
* Evaluación de $U(P_0)$, $\nabla U(P_0)$ y $D_u U(P_0)$ en el punto inicial.
* Verificación numérica del teorema $-\|\nabla U\| \le D_u U \le \|\nabla U\|$ con $200$ vectores aleatorios.
* Simulación de $36$ sensores direccionales alrededor del agente autónomo.
* Prueba controlada de manejo de excepciones (`ValueError` ante el vector nulo $v = (0,0)$).
* Análisis de sensibilidad del gradiente variando el tamaño de paso $h \in \{10^{-1}, 10^{-3}, 10^{-5}, 10^{-7}\}$.
* Ejecución del algoritmo de Descenso del Gradiente y exportación automática de las 3 figuras (`.png` y `.pdf` a `300 dpi`) dentro de `latex/figuras/`.

### 2. Ejecutar la verificación simbólica exacta (Auditoría Analítica)
```bash
python verificacion_sympy.py
```
Calcula las derivadas parciales exactas mediante `SymPy`, muestra los valores analíticos de las primeras dos iteraciones ($P_1$ y $P_2$) y genera la tabla de porcentaje de error relativo respecto a los cálculos numéricos.

---

## Parámetros Configurables para Defensa en Vivo

En la parte superior de `main.py` se encuentran centralizadas las variables principales del escenario para realizar pruebas en tiempo real sin modificar la lógica matemática:

| Variable en `main.py` | Valor Base | Descripción e Impacto en la Simulación |
| :--- | :--- | :--- |
| `P0` | `(0.0, 0.0)` | Punto de arranque del agente autónomo. Modificarlo cambia la región del campo potencial y la ruta alrededor de los obstáculos. |
| `META` | `(5.0, 5.0)` | Coordenadas del mínimo global de atracción ($k_a = 1.0$). |
| `OBSTACULOS` | `[(2.0, 2.6), (3.4, 1.8)]` | Lista de diccionarios con centro, amplitud $A_i$ y radio $\sigma_i$ de cada máximo local de repulsión. |
| `V_PRUEBA` | `(3.0, 4.0)` | Vector dirección arbitrario para evaluar $D_u U(P_0)$. Cambia la tasa de cambio direccional medida sin alterar la trayectoria $-\nabla U$. |
| `ALPHA` | `0.08` | Tasa de aprendizaje ($\alpha$). Valores pequeños producen pasos suaves y lentos; valores muy altos generan oscilaciones o divergencia. |
| `H_DEFAULT` | `1e-5` | Tamaño de paso $h$ utilizado en las diferencias finitas centradas. |

---

## Salidas Generadas

Al ejecutar `python main.py`, se exportan en `latex/figuras/` seis archivos en alta resolución (`300 dpi`):
1. **`fig1_superficie_3d` (`.png` / `.pdf`):** Superficie tridimensional $z = U(x,y)$ con la trayectoria de navegación trazada sobre el relieve.
2. **`fig2_contorno_2d` (`.png` / `.pdf`):** Mapa de curvas equipotenciales, campo vectorial normalizado $-\nabla U / \|\nabla U\|$, vector unitario de prueba $u$ y pasos discretos $P_k$.
3. **`fig3_convergencia` (`.png` / `.pdf`):** Curvas de convergencia del potencial $U(x_k, y_k)$ a lo largo de las iteraciones comparando distintas tasas de aprendizaje $\alpha$.

---

## Equipo de Desarrollo

* **Fernando Reyes Gómez** — *Líder de Equipo* | Arquitectura de software, motor numérico (`calculo_vectorial.py`) y orquestación (`main.py`).
* **Integrante 2** — Modelado matemático, desarrollo analítico y verificación simbólica (`verificacion_sympy.py`).
* **Integrante 3** — Visualización científica a 300 dpi (`graficas.py`) y ensamblaje del artículo técnico en $\LaTeX$.

**Docente:** Dr. Alonso Guadalupe Hernández Mendoza  
**Asignatura:** Cálculo Vectorial — 4.° Cuatrimestre  
**Institución:** Universidad Politécnica de Chiapas (Suchiapa, Chiapas, México)