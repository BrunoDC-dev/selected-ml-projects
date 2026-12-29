"""Discretization and tabular Q-learning from the simulation study.

Input order: weakest rotor force ratio, height deficit in m, excess descent
speed in m/s and absolute yaw rate in rad/s. The caller supplies a table.
"""

ESPERAR = 0
ACTIVAR = 1

CORTES_ROTOR = (0.25, 0.5, 0.75, 0.9)
CORTES_ALTURA = (0.03, 0.09, 0.2)
CORTES_VELOCIDAD = (0.1, 0.3, 0.6)
CORTES_GIRO = (0.5, 1.0, 2.0, 4.0)
ESCALONES_ROTOR = len(CORTES_ROTOR) + 1
ESCALONES_ALTURA = len(CORTES_ALTURA) + 1
ESCALONES_VELOCIDAD = len(CORTES_VELOCIDAD) + 1
ESCALONES_GIRO = len(CORTES_GIRO) + 1
CASILLEROS = ESCALONES_ROTOR * ESCALONES_ALTURA * ESCALONES_VELOCIDAD * ESCALONES_GIRO


def escalon_rotor(valor):
    """Lower rotor force ratios indicate more severe faults. Equality goes up a bin."""
    escalon = 0
    for corte in CORTES_ROTOR:
        if valor >= corte:
            escalon = escalon + 1
    return escalon


def escalon_creciente(valor, cortes):
    """For deficit, descent and yaw, equality stays in the lower bin."""
    escalon = 0
    for corte in cortes:
        if valor > corte:
            escalon = escalon + 1
    return escalon


def escalones(observacion):
    rotor = escalon_rotor(observacion[0])
    altura = escalon_creciente(observacion[1], CORTES_ALTURA)
    velocidad = escalon_creciente(observacion[2], CORTES_VELOCIDAD)
    giro = escalon_creciente(observacion[3], CORTES_GIRO)
    return [rotor, altura, velocidad, giro]


def casillero(observacion):
    """Map the four binned readings to an integer from 0 to 399."""
    rotor, altura, velocidad, giro = escalones(observacion)
    numero = rotor * ESCALONES_ALTURA + altura
    numero = numero * ESCALONES_VELOCIDAD + velocidad
    numero = numero * ESCALONES_GIRO + giro
    return numero


def escalones_de_casillero(numero):
    """Invert the state index to recover its four bins."""
    giro = numero % ESCALONES_GIRO
    numero = numero // ESCALONES_GIRO
    velocidad = numero % ESCALONES_VELOCIDAD
    numero = numero // ESCALONES_VELOCIDAD
    altura = numero % ESCALONES_ALTURA
    rotor = numero // ESCALONES_ALTURA
    return [rotor, altura, velocidad, giro]


def actualizar_q(tabla, casillero, accion, recompensa, siguiente, final, alfa, gamma):
    """Update one table entry and return its change. Terminal targets use only the reward."""
    objetivo = recompensa
    if not final:
        mejor_siguiente = max(tabla[siguiente][ESPERAR], tabla[siguiente][ACTIVAR])
        objetivo = recompensa + gamma * mejor_siguiente
    anterior = tabla[casillero][accion]
    tabla[casillero][accion] = anterior + alfa * (objetivo - anterior)
    return tabla[casillero][accion] - anterior


def elegir_accion(tabla, casillero):
    """Raise the alarm only when its estimated value strictly exceeds waiting."""
    if tabla[casillero][ACTIVAR] > tabla[casillero][ESPERAR]:
        return ACTIVAR
    return ESPERAR
