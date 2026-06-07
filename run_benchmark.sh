#!/usr/bin/env bash
# run_benchmark.sh — Prepara o ambiente para o benchmark WearOS TinyML
#
# O que faz:
#   1. Mata qualquer processo na porta 3000
#   2. Instala dependências Python
#   3. Sobe o servidor Node em background (porta 3000)
#   4. Treina os 4 modelos no FallTL e faz upload para o servidor
#      Modelos: dense_nn (FFT) | mobilenet_1d (FFT) | lstm (RAW) | tcn (RAW)
#
# Uso:
#   chmod +x run_benchmark.sh
#   ./run_benchmark.sh

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
SERVER_URL="http://127.0.0.1:3000"

GREEN='\033[0;32m'; RED='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

WATCH_PKG="com.example.wearostinymlbenchmark"

# ── 0. Verificar ferramentas ──────────────────────────────────────────────────
command -v node    >/dev/null || error "node não encontrado. Instale Node.js >= 18."
command -v python3 >/dev/null || error "python3 não encontrado."
info "node $(node --version) | python $(python3 --version)"

# ── 0b. Limpar cache de modelos no relógio (via ADB) ─────────────────────────
if command -v adb >/dev/null 2>&1; then
    DEVICE=$(adb devices | awk 'NR>1 && $2=="device" {print $1; exit}')
    if [[ -n "$DEVICE" ]]; then
        info "Dispositivo ADB encontrado: $DEVICE"
        info "Limpando cache de modelos TFLite no relógio…"
        adb -s "$DEVICE" shell "rm -f /data/data/${WATCH_PKG}/files/*.tflite" 2>/dev/null \
            && info "Cache limpo — modelos antigos removidos." \
            || info "Nenhum modelo em cache para remover (ou sem permissão root)."
    else
        info "Nenhum dispositivo ADB conectado — pulando limpeza de cache."
        info "  → Conecte o relógio via ADB Wireless antes de rodar o app, ou limpe manualmente:"
        info "     adb shell rm /data/data/${WATCH_PKG}/files/*.tflite"
    fi
else
    info "adb não encontrado no PATH — pulando limpeza de cache."
fi

# ── 1. Dependências Python ────────────────────────────────────────────────────
info "Instalando dependências Python…"
pip install -q -r "$PROJECT_ROOT/scripts/requirements.txt"
info "Dependências OK"

# ── 2. Servidor ───────────────────────────────────────────────────────────────
# Mata qualquer processo na porta 3000 (por PID file ou por lsof)
if [[ -f "$PROJECT_ROOT/.server.pid" ]]; then
    OLD_PID=$(cat "$PROJECT_ROOT/.server.pid")
    if kill -0 "$OLD_PID" 2>/dev/null; then
        info "Encerrando servidor anterior (PID $OLD_PID)…"
        kill "$OLD_PID" && sleep 1
    fi
    rm -f "$PROJECT_ROOT/.server.pid"
fi
PORT_PIDS=$(lsof -ti tcp:3000 2>/dev/null || true)
if [[ -n "$PORT_PIDS" ]]; then
    info "Matando processo(s) na porta 3000: $PORT_PIDS"
    echo "$PORT_PIDS" | xargs kill -9 2>/dev/null || true
    sleep 1
fi

info "Iniciando servidor em background (porta 3000)…"
node "$PROJECT_ROOT/server/server.js" &
SERVER_PID=$!
echo "$SERVER_PID" > "$PROJECT_ROOT/.server.pid"
sleep 2

curl -s "$SERVER_URL/benchmark/models" >/dev/null 2>&1 \
    && info "Servidor respondendo em $SERVER_URL" \
    || info "Servidor iniciado (PID $SERVER_PID) — pode demorar alguns segundos"

# ── 3. Treinar e fazer upload ─────────────────────────────────────────────────
TRAINING_LOG="$PROJECT_ROOT/training_results.txt"
info "Treinando modelos no FallTL e fazendo upload… (pode demorar 10–30 min)"
python3 "$PROJECT_ROOT/scripts/train_and_export.py" --server "$SERVER_URL" 2>&1 | tee "$TRAINING_LOG"
info "Modelos treinados e enviados ao servidor."
info "Resultado completo do treino salvo em: training_results.txt"

# ── Pronto ────────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}════════════════════════════════════════${NC}"
echo -e "${GREEN}  Servidor rodando (PID $SERVER_PID)${NC}"
echo -e "${GREEN}  Modelos disponíveis em $SERVER_URL${NC}"
echo -e "${GREEN}  Próximo passo:${NC}"
echo -e "${GREEN}    1. Certifique-se que o relógio NÃO está carregando${NC}"
echo -e "${GREEN}    2. Abra o app — ele baixará os novos modelos automaticamente${NC}"
echo -e "${GREEN}    3. Toque em ▶ Iniciar e aguarde a tela apagar${NC}"
echo -e "${GREEN}    4. Após vibrar 2×, o benchmark está rodando${NC}"
echo -e "${GREEN}    5. Aguarde vibração 3× = concluído; envie via MQTT no app${NC}"
echo -e "${GREEN}  Para parar o servidor: kill \$(cat .server.pid)${NC}"
echo -e "${GREEN}════════════════════════════════════════${NC}"
