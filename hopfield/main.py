# ============================================
# HOPFIELD ZODIACO — ENTRADA POR MATRIZ 0/1
# SIN IMPORTS
# - LEE PATRONES DESDE data/patterns_index.txt
# - ENTRENA (HEBB), DIAGONAL EN 0
# - RECALL Y COMPARACION: OVERLAP COMO CRITERIO PRINCIPAL
# - IMPRIME CADA COMPARACION ETIQUETA POR ETIQUETA (PASO A PASO)
# ============================================

# -------- UTILIDADES CONSOLA / NUMEROS --------
def ask_str(msg):
    print(msg, end="")
    return input().strip()

def ask_int(msg, default=None, min_val=None):
    print(msg, end="")
    s = input().strip()
    if s == "":
        if default is not None:
            return default
        return 0
    neg = False
    if s[0:1] == "-":
        neg = True
        s2 = s[1:]
    else:
        s2 = s
    if s2 == "" or not all(c.isdigit() for c in s2):
        return ask_int(msg, default, min_val)
    n = 0
    i = 0
    while i < len(s2):
        n = n * 10 + (ord(s2[i]) - ord('0'))
        i += 1
    if neg:
        n = -n
    if min_val is not None and n < min_val:
        return ask_int(msg, default, min_val)
    return n

# -------- PARSEO / FORMATO --------
def parse_values_from_string(s, allowed):
    # REEMPLAZA COMAS POR ESPACIOS
    t = ""
    i = 0
    while i < len(s):
        ch = s[i]
        t += " " if ch == "," else ch
        i += 1
    parts = t.split()
    vals = []
    i = 0
    while i < len(parts):
        p = parts[i].strip()
        neg = False
        if p[0:1] == "-":
            neg = True
            p2 = p[1:]
        else:
            p2 = p
        if p2 == "" or not all(c.isdigit() for c in p2):
            raise ValueError("VALOR NO ENTERO: " + p)
        num = 0
        j = 0
        while j < len(p2):
            num = num * 10 + (ord(p2[j]) - ord('0'))
            j += 1
        if neg:
            num = -num
        # VALIDAR PERMITIDO
        ok = False
        k = 0
        while k < len(allowed):
            if num == allowed[k]:
                ok = True
                break
            k += 1
        if not ok:
            raise ValueError("VALOR NO PERMITIDO: " + str(num))
        vals.append(num)
        i += 1
    return vals

def bin_to_bipolar(vec01):
    # CONVIERTE 0/1 A -1/1
    out = []
    i = 0
    while i < len(vec01):
        out.append(2 * vec01[i] - 1)
        i += 1
    return out

def fmt_vec(v):
    # FORMATO RESUMIDO PARA IMPRESION PARCIAL
    s = "["
    i = 0
    while i < len(v):
        if i > 0:
            s += ", "
        s += f"{v[i]:>2d}"
        i += 1
    s += "]"
    return s

# -------- LECTOR DE ARCHIVOS --------
def read_text(path):
    try:
        f = open(path, "r", encoding="utf-8")
    except:
        raise ValueError("NO SE PUDO ABRIR: " + path)
    data = f.read()
    f.close()
    return data

def load_index(path_index):
    # DEVUELVE LISTAS PARALELAS: labels[], files[]
    txt = read_text(path_index)
    lines = txt.splitlines()
    labels = []
    files = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line != "" and line[0:1] != "#":
            # LABEL Y RUTA SEPARADOS POR PRIMER ESPACIO
            p = 0
            while p < len(line) and line[p] != " ":
                p += 1
            if p == len(line):
                raise ValueError("LINEA INVALIDA EN INDEX: " + line)
            label = line[:p].strip()
            path = line[p:].strip()
            if label == "" or path == "":
                raise ValueError("LINEA INVALIDA EN INDEX: " + line)
            labels.append(label)
            files.append(path)
        i += 1
    if len(labels) == 0:
        raise ValueError("INDEX VACIO.")
    return labels, files

def load_patterns_from_files(files, rows, cols):
    # LEE CADA ARCHIVO CON 0/1 (ROWS*COLS) Y CONVIERTE A -1/1
    patterns = []
    total = rows * cols
    i = 0
    while i < len(files):
        content = read_text(files[i])
        vals01 = parse_values_from_string(content, [0, 1])
        if len(vals01) != total:
            raise ValueError("ARCHIVO " + files[i] + ": ESPERADOS " + str(total) + " VALORES, HAY " + str(len(vals01)))
        patterns.append(bin_to_bipolar(vals01))
        i += 1
    return patterns

# -------- ALGEBRA HOPFIELD --------
def zeros_matrix(n):
    W = []
    i = 0
    while i < n:
        fila = []
        j = 0
        while j < n:
            fila.append(0)
            j += 1
        W.append(fila)
        i += 1
    return W

def outer_product(x):
    n = len(x)
    M = []
    i = 0
    while i < n:
        fila = []
        j = 0
        while j < n:
            fila.append(x[i] * x[j])
            j += 1
        M.append(fila)
        i += 1
    return M

def add_matrices(A, B):
    n = len(A)
    C = []
    i = 0
    while i < n:
        fila = []
        j = 0
        while j < n:
            fila.append(A[i][j] + B[i][j])
            j += 1
        C.append(fila)
        i += 1
    return C

def zero_diagonal(W):
    i = 0
    while i < len(W):
        W[i][i] = 0
        i += 1

def mat_vec(W, s):
    n = len(W)
    y = []
    i = 0
    while i < n:
        acc = 0
        j = 0
        while j < n:
            acc += W[i][j] * s[j]
            j += 1
        y.append(acc)
        i += 1
    return y

def sign(x):
    if x >= 0:
        return 1
    return -1

def synchronous_update(W, s):
    y = mat_vec(W, s)
    out = []
    i = 0
    while i < len(y):
        out.append(sign(y[i]))
        i += 1
    return out

def asynchronous_update(W, s):
    out = []
    i = 0
    while i < len(s):
        out.append(s[i])
        i += 1
    i = 0
    while i < len(out):
        h = 0
        j = 0
        while j < len(out):
            h += W[i][j] * out[j]
            j += 1
        out[i] = sign(h)
        i += 1
    return out

def energy(W, s):
    acc = 0
    n = len(s)
    i = 0
    while i < n:
        j = 0
        while j < n:
            acc += s[i] * W[i][j] * s[j]
            j += 1
        i += 1
    return -0.5 * (acc * 1.0)

def train_hebb(patterns):
    if len(patterns) == 0:
        raise ValueError("SE REQUIEREN PATRONES.")
    n = len(patterns[0])
    i = 0
    while i < len(patterns):
        if len(patterns[i]) != n:
            raise ValueError("PATRONES DE DISTINTO TAMANO.")
        i += 1
    W = zeros_matrix(n)
    i = 0
    while i < len(patterns):
        op = outer_product(patterns[i])
        W = add_matrices(W, op)
        i += 1
    zero_diagonal(W)
    return W

# -------- METRICAS / COMPARACION --------
def negate(v):
    out = []
    i = 0
    while i < len(v):
        out.append(-v[i])
        i += 1
    return out

def hamming(a, b):
    if len(a) != len(b):
        return 10**9
    d = 0
    i = 0
    while i < len(a):
        if a[i] != b[i]:
            d += 1
        i += 1
    return d

def overlap(a, b):
    # M = (1/N) * SUM a_i * b_i EN [-1,1]
    if len(a) != len(b):
        return -2.0
    acc = 0
    i = 0
    while i < len(a):
        acc += a[i] * b[i]
        i += 1
    N = len(a)
    return acc / (N * 1.0)

def overlap_percent(a, b):
    # % EN [0,100] A PARTIR DE OVERLAP EN [-1,1]
    m = overlap(a, b)
    if m < -1.0:
        return 0.0
    return ((m + 1.0) * 50.0)

def ranking_by_overlap_then_hamming(state, labels, patterns):
    # CALCULA RANKING USANDO OVERLAP COMO CRITERIO PRINCIPAL Y HAMMING COMO DESEMPATE
    items = []  # (label, pct, is_neg, ham)
    i = 0
    while i < len(labels):
        pct_pos = overlap_percent(state, patterns[i])
        pct_neg = overlap_percent(state, negate(patterns[i]))
        if pct_pos >= pct_neg:
            ham = hamming(state, patterns[i])
            items.append((labels[i], pct_pos, False, ham))
        else:
            ham = hamming(state, negate(patterns[i]))
            items.append((labels[i], pct_neg, True, ham))
        i += 1
    # ORDENAR POR % DESC Y LUEGO HAMMING ASC (BURBUJA TALACHERA)
    n = len(items)
    a = 0
    while a < n:
        b = 0
        while b + 1 < n:
            if items[b+1][1] > items[b][1]:
                tmp = items[b]; items[b] = items[b+1]; items[b+1] = tmp
            elif items[b+1][1] == items[b][1]:
                if items[b+1][3] < items[b][3]:
                    tmp = items[b]; items[b] = items[b+1]; items[b+1] = tmp
            b += 1
        a += 1
    return items

# -------- MAIN --------
def main():
    print("=== HOPFIELD ZODIACO — ENTRADA POR MATRIZ 0/1 ===")

    rows = 10
    cols = 10
    total = rows * cols

    # 1) INDEX Y PATRONES
    index_path = "data/patterns_index.txt"
    try:
        labels, files = load_index(index_path)
    except:
        # FALLBACK POR SI FALTA EL INDEX
        labels = ["virgo","tauro","acuario","libra","escorpio"]
        files  = ["data/patterns/virgo.txt",
                  "data/patterns/tauro.txt",
                  "data/patterns/acuario.txt",
                  "data/patterns/libra.txt",
                  "data/patterns/escorpio.txt"]
    print("CARGANDO PATRONES:", labels)
    patterns = load_patterns_from_files(files, rows, cols)

    # 2) ENTRENAR
    print("ENTRENANDO (HEBB)...")
    W = train_hebb(patterns)
    print("LISTO. W:", len(W), "x", len(W))

    # 3) DINAMICA
    mode = ask_str("MODO DE ACTUALIZACION [sync/async]: ").lower()
    if mode != "sync" and mode != "async":
        print("USANDO 'sync'.")
        mode = "sync"
    steps = ask_int("PASOS MAXIMOS (EJ. 15): ", 15, 1)

    # 4) LOOP DE PRUEBAS (SOLO MATRIZ PEGADA)
    print("\n--- RECONOCIMIENTO ---")
    print("PEGA LA MATRIZ 10x10 EN 0/1 (ESPACIOS O COMAS). ENTER VACIO PARA SALIR.")

    while True:
        print("\nPEGA TU MATRIZ (TERMINA CON LINEA VACIA):")
        collected = ""
        while True:
            line = input()
            if line is None:
                break
            line = line.strip()
            if line == "":
                break
            if collected == "":
                collected = line
            else:
                collected += " " + line

        if collected.strip() == "":
            print("FIN.")
            break

        try:
            s01 = parse_values_from_string(collected, [0,1])
        except Exception as e:
            print("ERROR:", e)
            continue
        if len(s01) != total:
            print("ERROR: SE ESPERABAN", total, "VALORES; RECIBIDOS", len(s01))
            continue
        s0 = bin_to_bipolar(s01)

        # DINAMICA HOPFIELD
        e0 = energy(W, s0)
        print("[0] E={:.1f}".format(e0), "s(0) (PARCIAL) =", fmt_vec(s0[:20]), "...")
        t = 1
        s_cur = s0
        while t <= steps:
            if mode == "sync":
                s_next = synchronous_update(W, s_cur)
            else:
                s_next = asynchronous_update(W, s_cur)
            e = energy(W, s_next)
            print("[" + str(t) + "] E={:.1f}".format(e))
            # CHEQUEO CONVERGENCIA
            same = True
            i = 0
            while i < len(s_cur):
                if s_cur[i] != s_next[i]:
                    same = False
                    break
                i += 1
            s_cur = s_next
            if same:
                break
            t += 1

        # CLASIFICACION: OPCION SIMPLE — USAR s_final
        state = s_cur

        # IMPRESION PASO A PASO DE CADA COMPARACION CONTRA CADA SIGNO
        print("\n=== COMPARACION DETALLADA CONTRA CADA SIGNO ===")
        i = 0
        while i < len(labels):
            lab = labels[i]
            pat = patterns[i]
            pat_neg = negate(pat)

            # OVERLAP POS Y NEG
            ov_pos = overlap_percent(state, pat)
            ov_neg = overlap_percent(state, pat_neg)
            # HAMMING POS Y NEG
            ham_pos = hamming(state, pat)
            ham_neg = hamming(state, pat_neg)

            # ELECCION MEJOR LADO PARA ESTA ETIQUETA
            if ov_pos >= ov_neg:
                chosen = "POS"
                ov_best = ov_pos
                ham_best = ham_pos
            else:
                chosen = "NEG"
                ov_best = ov_neg
                ham_best = ham_neg

            # PRINT POR COMPARACION
            print("LABEL:", lab)
            print("  OVERLAP POS: {:5.1f}% | HAMMING POS: {}".format(ov_pos, ham_pos))
            print("  OVERLAP NEG: {:5.1f}% | HAMMING NEG: {}".format(ov_neg, ham_neg))
            print("  -> ELEGIDO:", chosen, "| OVERLAP=", "{:5.1f}%".format(ov_best), "| HAMMING=", ham_best)
            i += 1

        # RANKING FINAL (OVERLAP COMO CRITERIO PRINCIPAL, HAMMING DESEMPATE)
        scores = ranking_by_overlap_then_hamming(state, labels, patterns)
        best = scores[0]
        conf = 0.0
        if len(scores) > 1:
            conf = scores[0][1] - scores[1][1]

        print("\n=== RESULTADO FINAL ===")
        print("PASOS UTILIZADOS:", t)
        print("ENERGIA FINAL:", "{:.1f}".format(energy(W, state)))
        print("PREDICCION:", best[0], "(NEGADO)" if best[2] else "")
        print("SIMILITUD (OVERLAP):", "{:.1f}%".format(best[1]))
        print("CONFIANZA (GAP):", "{:.1f} PTS".format(conf))
        if conf < 3.0:
            print("AVISO: RESULTADO AMBIGUO (GAP < 3 PUNTOS).")

        print("\nRANKING (OVERLAP %, TIE-BREAK HAMMING):")
        i = 0
        while i < len(scores):
            lab, pct, is_neg, ham = scores[i]
            tag = "(NEG)" if is_neg else "    "
            lab_pad = lab
            while len(lab_pad) < 9:
                lab_pad += " "
            print("  " + lab_pad + "  " + tag + "  " + "{:5.1f}%".format(pct) + "  HAM=" + str(ham))
            i += 1

if __name__ == "__main__":
    main()
