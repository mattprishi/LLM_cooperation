# LLM_cooperation

Шесть агентов играют двумя командами по три. В каждом раунде агент решает, сохранить монету или вложить её в проект. Для командного проекта нужны два вклада, для общего нужны четыре.

В 39 тройках игр Qwen3.5-27B доля общих вкладов составила 48,89% в K/G, 29,23% в Balanced и 36,30% в Global Boost.

[Правила и выплаты](game.py) · [Игровой цикл](engine.py) · [Промпты](prompts.py) · [Результаты 117 игр](results.csv)

## Запуск

Проверка игрового цикла на CPU с тестовыми ответами.

~~~sh
python3 run.py --mode fixture --seed 82426203 --out runs/fixture
~~~

Для игры с моделью нужен vLLM 0.17.1 и локальный снимок Qwen3.5-27B. Укажите его каталог в `MODEL_DIR`. [Ревизия весов](https://huggingface.co/Qwen/Qwen3.5-27B/tree/fc05daec18b0a78c049392ed2e771dde82bdf654)

~~~sh
vllm serve "$MODEL_DIR" --served-model-name qwen35-27b --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 32768 --max-num-seqs 32 \
  --gpu-memory-utilization 0.85 --max-cudagraph-capture-size 32 --no-enable-prefix-caching \
  --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}' --language-model-only
~~~

В другом терминале запустите тройку игр с общим сидом.

~~~sh
python3 run.py --seed 82426203 --out runs/qwen
~~~

Флаг `--economy balanced` выбирает одну экономику, `--baseline-seeds` берёт все 39 сидов из `results.csv`. Журналы раундов и CSV завершённых игр сохраняются в `--out`. Для продолжения используйте ту же команду и тот же каталог. После запроса с неизвестной доставкой начните новый прогон.
