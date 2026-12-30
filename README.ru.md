# ygg-genkeys-gpu-cpp

[Русский](README.ru.md) | [English](README.md)

[![CI](https://github.com/oldnick85/ygg-genkeys-gpu-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/oldnick85/ygg-genkeys-gpu-cpp/actions/workflows/ci.yml)
[![Release](https://github.com/oldnick85/ygg-genkeys-gpu-cpp/actions/workflows/release.yml/badge.svg)](https://github.com/oldnick85/ygg-genkeys-gpu-cpp/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

GPU-ускоренный майнер «высоких адресов» Yggdrasil: C++23, бэкенды CUDA и
OpenCL и чисто процессорный запасной путь. Проект — наследник
[yggdrasil-cpp-genkeys](https://github.com/oldnick85/yggdrasil-cpp-genkeys):
проверенная доменная логика, соглашения командной строки и золотые тест-векторы
перенесены из него, а криптографическое ядро переписано как код, переносимый
между хостом и GPU, — та же арифметика исполняется и на NVIDIA GPU, и на CPU;
OpenCL-бэкенд поставляет тот же поиск как исходник OpenCL C, который
драйвер-ICD компилирует в рантайме.

CMake и Meson — полноправные системы сборки. Тестовый набор (googletest —
внешняя зависимость, в репозитории ничего не вендорится) покрывает
криптоядро, схему адресации, все три движка и командную строку; CI дополнительно
прогоняет набор под ASan+UBSan, линтит исходники clang-tidy и публикует
Doxygen-справку по API.

## Как устроен поиск

IPv6-адрес Yggdrasil для ed25519-публичного ключа (см. `src/address.go`
в [yggdrasil-go](https://github.com/yggdrasil-network/yggdrasil-go)):

```
address = 0x02 | z | остальные-биты(~pubkey)
```

где `z` — число ведущих нулевых бит публичного ключа; второй байт адреса
буквально кодирует его. У обычного ключа `z = 0` (адрес `200:…`); каждый
дополнительный нулевой бит удваивает ожидаемое время поиска — поэтому `z`
это «высота» адреса: `212:…` означает `z = 18`, `21f:…` — `z = 31`.

Одна попытка: сгенерировать 32-байтовый seed → публичный ключ ed25519
(`SHA-512` от seed, клампинг в скаляр и одно скалярное умножение на
фиксированной базе) → посчитать ведущие нули. Вероятность `z` нулевых бит —
`2^-z`, поэтому:

| цель z | попыток   | 24-поточный CPU (1.08M/s измерено) | GPU ~3M keys/s | GPU ~26M keys/s |
|-------|-----------|--------------------------------|----------------|-----------------|
| 30    | 1.1·10⁹   | ~17 мин                        | ~6 мин         | ~40 с            |
| 40    | 1.1·10¹²   | ~12 дней                       | ~4.2 дня       | ~12 ч            |
| 50    | 1.1·10¹⁵   | ~33 года                       | ~12 лет        | ~1.4 года        |

Ориентиры из открытых материалов: X25519 (переменная база — сложнее нашего
случая с фиксированной базой) достигал 2.86M оп/с на GTX 1080
([статья CNS'18](https://zhengfangyu.github.io/assets/papers/CNS2018-X25519.pdf));
[ygglkan](https://github.com/averyanalex/ygglkan) (Rust + Vulkan) заявляет
3.0 MH/s на RX 6800. Свои цифры с CUDA меряйте `ygg_genkeys_bench` на своём
железе — CUDA-сборки бенчмаркат GPU-движок, а OpenCL-сборки добавляют строку
`opencl engine`.

## Сборка

Требуется: компилятор C++23 (GCC 13+/Clang 17+), CMake ≥ 3.20 или Meson ≥ 1.2
и, при желании GPU-бэкендов, — CUDA-тулкит и/или ICD-заголовки OpenCL
(`ocl-icd-opencl-dev` в Debian/Ubuntu). GCC 13 работает из коробки:
вызовы `std::print`/`std::println` идут через маленький полифилл
`src/util/print.hpp`, откатывающийся на `std::format`, если в libstdc++
ещё нет `<print>` (GCC 14). Тестовая зависимость (GoogleTest)
внешняя и подхватывается автоматически: при наличии системного пакета
(`libgtest-dev` в Debian/Ubuntu, `gtest-devel` в Fedora, `googletest` из
Homebrew) используется он, иначе обе системы сборки на этапе конфигурирования
скачивают зафиксированный GoogleTest v1.18.0 (Meson — через wrapdb-wrap
`subprojects/gtest.wrap`, CMake — через FetchContent); ничего не вендорится.

### CMake

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/ygg-genkeys-gpu-cpp -h

# тесты + бенчмарки
cmake --build build --target ygg_genkeys_tests ygg_genkeys_bench
./build/ygg_genkeys_tests   # 73 теста / 15 наборов (71 в CUDA-сборке, 74 в OpenCL-сборке)
./build/ygg_genkeys_bench 2  # микробенчмарки

# покрытие (gcovr)
cmake -S . -B build-cov -DCMAKE_BUILD_TYPE=Debug -DENABLE_COVERAGE=ON -DBUILD_BENCH=OFF
cmake --build build-cov
./build-cov/ygg_genkeys_tests
gcovr -r . --txt --gcov-ignore-parse-errors suspicious_hits.warn_once_per_file
```

CUDA включается автоматически, если найден `nvcc`
(`-DENABLE_CUDA=OFF` — отключить, `-DCMAKE_CUDA_ARCHITECTURES=native` —
переопределить целевую архитектуру). OpenCL-бэкенд опционален и по умолчанию
выключен: добавьте `-DENABLE_OPENCL=ON` (нужен `ocl-icd-opencl-dev`).

### Meson

```bash
meson setup build-meson -Dbuildtype=release
meson compile -C build-meson
meson test -C build-meson        # тот же googletest-набор
./build-meson/ygg-genkeys-gpu-cpp -h
```

Без системного GoogleTest первый `meson setup` скачивает зафиксированный
GoogleTest v1.18.0 (`subprojects/gtest.wrap`, сеть нужна один раз) и собирает
его как subproject; `-Dbuild_tests=false` исключает googletest полностью.

CUDA-бэкенд подхватывается автоматически, если `nvcc` есть в `PATH`
(`-Denable_cuda=false` — отключить, `-Dgpu_arch=sm_80` — вместо `native`,
`-Dnvcc_ccbin=g++-14` — указать nvcc другой хост-компилятор).
nvcc компилирует `src/engine/cuda/kernels.cu` через `custom_target`, и объект
линкуется в приложение вместе с libcudart — стандартный паттерн для Meson-
проектов, которым нужен CUDA без родной поддержки языка.

OpenCL-бэкенд опционален и по умолчанию выключен: добавьте
`-Denable_opencl=true` (нужен `ocl-icd-opencl-dev`; pkg-config `OpenCL`
ищется на этапе конфигурирования). Исходник ядра
`src/engine/opencl/opencl_kernels.cl` встраивается в бинарник при сборке
(`scripts/embed_cl.py` генерирует raw-string-заголовок) и компилируется
драйвером OpenCL в рантайме — файлов данных рядом с бинарником нет.

Meson дополнительно даёт три цели качества:

```bash
meson compile -C build-meson docs          # Doxygen-справка -> <builddir>/doxygen/html
meson compile -C build-meson clang-tidy   # линт исходников (конфиг: .clang-tidy)
meson compile -C build-meson test-sanitize  # весь набор под ASan+UBSan (build-sanitize/)
```

(то же самое через `ninja -C build-meson docs clang-tidy test-sanitize`;
CMake-сборка даёт те же цели `docs` и `clang-tidy` плюс
`-DENABLE_SANITIZERS=ON`.)

### Заметки по CUDA-сборке

* `nvcc` должен быть виден **на этапе конфигурирования**. Пакет Ubuntu
  `nvidia-cuda-toolkit` ставит его в `/usr/bin`; пакеты NVIDIA — в
  `/usr/local/cuda/bin` (сделайте `export PATH=/usr/local/cuda/bin:$PATH`
  перед `meson setup` и используйте свежий каталог сборки — проверка
  тулкита кэшируется в уже сконфигурированном builddir).
* У nvcc есть ограничение на версию хост-компилятора, зависящее от релиза
  тулкита: `nvidia-cuda-toolkit` 12.4–12.6 в Ubuntu принимает GCC ≤ 13,
  CUDA 12.8+ — GCC ≤ 14, GCC 15 — уже поколение CUDA 13.x. Точный максимум
  написан прямо в сообщении об ошибке («gcc versions later than N are not
  supported»). На передовом дистрибутиве поставьте рядом `g++-13` (или
  `g++-14`) и укажите его nvcc: `-Dnvcc_ccbin=g++-13` (Meson) /
  `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13` (CMake). Симптом без этого —
  `#error -- unsupported GNU version` из `crt/host_config.h`. Не глушите это
  флагом `-allow-unsupported-compiler`: тут криптографический код, и
  неправильно компилирующий хост-компилятор — неприемлемый риск.
* Архитектура GPU по умолчанию `native` (установленная карта); переопределяется
  через `-Dgpu_arch=sm_80` (Meson) / `-DCMAKE_CUDA_ARCHITECTURES=...` (CMake).
* Обе системы сборки передают nvcc `--expt-relaxed-constexpr`: ядро и общие
  крипто-заголовки вызывают функции-члены `std::array` (`operator[]`,
  `data()`) из `__host__ __device__` / `__global__`-кода, а это именно те
  host-only constexpr-вызовы, которые расширение и разрешает. Это же
  лекарство предлагает сама диагностика nvcc; без флага — десятки
  предупреждений `#20013-D`/`#20015-D` и жёсткая ошибка на `kernels.cu`
  («calling a constexpr `__host__` function from a `__global__` function is
  not allowed»).
* В CUDA-сборках `ygg_genkeys_bench` также измеряет скорость устройства, а
  `--gpu` отказывается стартовать при провале самотеста устройства.

### OpenCL: заметки по сборке

* Бэкенду на этапе сборки нужны только ICD-лоадер с заголовками:
  `sudo apt install ocl-icd-opencl-dev` (Debian/Ubuntu; `opencl-headers` +
  `ocl-icd` в Fedora). Драйвер NVIDIA регистрирует свой ICD сам — `clinfo`
  должен показать GPU до первого запуска.
* Включение: `-Denable_opencl=true` (Meson) / `-DENABLE_OPENCL=ON` (CMake).
  `--opencl` форсирует бэкенд; авто-режим предпочитает CUDA, затем OpenCL,
  затем CPU. `-B/--blocks` переопределяет число рабочих групп (авто =
  compute units × сколько 30 КиБ comb-групп входит в local-память — в
  OpenCL нет occupancy-калькулятора).
* Требования к устройству: OpenCL 1.2 и `cl_khr_int64_base_atomics` (все
  десктопные драйверы NVIDIA/AMD/Intel, PoCL на 64-битных хостах). Драйвер
  компилирует встроенный исходник ядра при старте движка; провал сборки
  всплывает как ошибка движка вместе с логом драйвера. Ядро держится
  языковых правил OpenCL C 1.2 — в частности 64-битные атомики
  `cl_khr_int64_base_atomics` пишутся как `atom_add`-варианты (`atomic_*`
  в 1.2 — только 32-битное ядро), и CI проверяет `.cl` фронтендом clang.
* Диагностика: любой отказ движка печатает строку в stderr
  (`ygg opencl: ...` — платформа/ICD не видны, отказ контекста, лог
  `clBuildProgram` драйвера, провал самотеста устройства), поэтому лог
  `meson test` и запуск голого тест-/бенч-бинаря несут причину, даже если
  никто не спросил `Error()`. Отказ инициализации с ПУСТЫМ `Error()`
  считается багом движка — тесты требуют, чтобы причина записывалась
  всегда (на первом реальном GPU движок однажды молча прервал инициализацию:
  вердикт самотеста читался с ещё не установленного флага `ok_`).
* `YGG_OPENCL_ALLOW_CPU=1` расширяет фильтр устройства до ЛЮБОГО, включая
  CPU-рантаймы (PoCL) — для смоука ядра без GPU и для CI-задания
  `opencl-pocl`, которое гоняет весь бэкенд (реальный `clBuildProgram`,
  самотест на устройстве, персистентный поиск, хит-ринг, `Stop`) на
  CPU-устройстве PoCL. Продакшн-умолчание — только GPU. На CPU-устройствах
  движок сам оставляет одну рабочую группу запаса от заявленных CU:
  CPU-рантаймы обслуживают команды контрольной очереди тем же пулом нитей,
  что и ядра (без запаса на PoCL 6.0 — дедлок), а у GPU-драйверов есть
  выделенная аппаратура под очереди — там сетка полная.
* `--opencl` отказывается стартовать при провале самотеста устройства (три
  вектора RFC 8032, вычисленные на устройстве) — ровно как `--gpu`.
* В OpenCL-сборках `ygg_genkeys_bench` добавляет строку `opencl engine`.
  Алгоритм тот же, что в CUDA, но ядро JIT-компилируется и размер сетки —
  оценка: ожидайте немного ниже CUDA и подбирайте `-B`.

### Нет GPU? Ожидаемая диагностика

Бинарник, собранный без CUDA-тулкита, переводит `--gpu` на CPU с
предупреждением; то же с `--opencl` в сборке без поддержки OpenCL:

```
warning: --gpu requested but this binary was built without CUDA support (nvcc was not available at configure time); using the CPU backend
warning: --opencl requested but this binary was built without OpenCL support (ocl-icd-opencl-dev + -Denable_opencl=true at configure time); using the CPU backend
```

Сборка с GPU-бэкендом без видимого устройства в авто-режиме печатает
диагностику и работает на CPU (форсированный бэкенд превращает отсутствие
устройства в ошибку):

```
GPU backends unavailable (cuda: no CUDA device visible to this process; opencl: no OpenCL platform visible to this process (is an ICD installed?)); falling back to CPU
error: OpenCL backend unavailable: no OpenCL platform visible to this process (is an ICD installed?)
```

## Использование

```
Usage:
  ygg-genkeys-gpu-cpp [-t <N>] [-T <SEC>] [-z <BITS>] [-m <BITS>] [-B <N>] [-v] [-n] [--subnet] [--cpu] [--gpu] [--opencl] [-h]

    -t, --threads <N>          worker threads (0 = all cores)
    -T, --timeout <SEC>        stop after SEC seconds (0 = unlimited)
    -z, --target-zeros <BITS>  stop once BITS leading zero bits are found
    -m, --min-z <BITS>         engine hit threshold: report keys with at least BITS zero bits
    -B, --blocks <N>           GPU grid size in blocks, CUDA/OpenCL (0 = autodetect)
    -v, --verbose              verbose statistics
    -n, --ipv6-nice            search for zero groups in the IPv6 address instead
        --subnet               also print the /64 subnet
        --cpu                  force the CPU backend
        --gpu                  force the CUDA backend
        --opencl               force the OpenCL backend
    -h, --help                 show this help message
```

CLI — небольшой собственный парсер (`src/app/options.cpp`): набор опций и
поведение старого `yggdrasil-cpp-genkeys` сохранены, значения принимаются во
всех обычных формах — `-t 8`, `-t8`, `-t=8`, `--threads 8`, `--threads=8` —
и булевы флаги можно объединять: `-vn`. Формат вывода — как у старого
инструмента:

```
----- 1.2s345ms --- 123456 keys tried
Priv: <seed||pub, 64 байта hex>
Pub:  <32 байта hex>
IP:   212:b008:8352:a194:a237:4512:987e:feb0
Subnet: 312:b008:8352:a194::/64        (с --subnet)
```

Примеры:

```bash
# классическое поведение: 8 потоков, стоп через 60 с
./ygg-genkeys-gpu-cpp -t 8 -T 60

# GPU (авто), verbose, охота z >= 30, заодно печатать подсеть
./ygg-genkeys-gpu-cpp -v -z 30 --subnet

# явный размер CUDA-сетки (число SM x N блоков по 256 потоков)
./ygg-genkeys-gpu-cpp --gpu -B 4096 -m 12

# OpenCL-бэкенд (AMD/Intel GPU или NVIDIA без nvcc при сборке)
./ygg-genkeys-gpu-cpp --opencl -m 12
```

## Архитектура

```
include/ygg_genkeys/  доменный слой: blobs/hex, IPv6-текст (RFC 5952),
                   адресация (порт yggdrasil-go), кандидат, seed-последовательность,
                   настройки
src/core/          переносимая криптография (подмножество C++17): sha512,
                   fe25519 (26/25-битные лимбы), ge25519 (расширенные
                   скрученные Эдвардса + comb-таблицы фиксированной базы,
                   сжатие/восстановление точек), ed25519 keygen — один и тот
                   же код компилируется и как хостовый C++23, и как код
                   устройства CUDA
src/engine/         абстракция IEngine:
                   cpu_engine   — пул std::jthread
                   cuda/        — kernels.cu (постоянное ядро поиска +
                                  самотест устройства) и cuda_engine.cpp
                                  (хостовая сторона CUDA Runtime API)
                   opencl/      — opencl_kernels.cl (то же постоянное ядро
                                  поиска как исходник OpenCL C 1.2:
                                  встраивается при сборке, компилируется
                                  драйвером в рантайме, симулируется на
                                  хосте как C++ через opencl_host_sim.hpp)
                                  и opencl_engine.cpp (хостовая сторона
                                  OpenCL)
src/app/            собственный CLI-парсер, цикл runner, main
src/util/           потокобезопасная очередь, Go-форматирование интервалов,
                   полифилл print/println (в libstdc++ 13 нет <print>)
tests/              googletest-набор + fe_oracle (намеренно простая эталонная
                   256-битная реализация) + сгенерированные золотые векторы
subprojects/        gtest.wrap — зафиксированный wrapdb-wrap, подтягивающий
                   GoogleTest v1.18.0 как subproject Meson при отсутствии
                   системного пакета
```

Единственная несистемная зависимость — googletest, и она внешняя: системный
пакет используется при наличии, иначе при конфигурировании скачивается
зафиксированный GoogleTest v1.18.0 (wrapdb-wrap в Meson / FetchContent в
CMake) — в репозитории ничего не вендорится. Оба
движка выводят seed одинаково —
`seed = base(24 случайных байта) || lane(u32 LE) || attempt(u32 LE)` —
что делает прогоны воспроизводимыми и позволяет тестам сверять логику CPU и
GPU.

### Стратегия верификации

* **золотые векторы**: keygen-векторы RFC 8032, 17 векторов seed→pub→IPv6 из
  старого проекта, вектор `address_test.go` из yggdrasil-go и
  сгенерированные векторы (источник истины — PyNaCl/hashlib;
  `scripts/gen_test_vectors.py` всё перегенерирует и перепроверяет);
* **oracle-фаззинг**: 400 случайных пар за прогон, каждая операция fe25519
  (add/sub/mul/sq/invert/neg/parity/pack) сверяется с наивным 256-битным
  big-integer-оракулом;
* **round-trip сжатия/восстановления точек**: каждое кодирование точки
  декодируется обратно через ref10-восстановление x по sqrt (`fe_sqrt_ratio`)
  и повторно кодируется побайтно совпадающе — золотые малые кратные, крайние
  точки (единица, точка порядка 4) и случайные выходы comb; инвертированный
  бит знака декодируется в отрицание точки, а не-кривые кодирования
  отвергаются;
* **симуляция ядра**: `kernels.cu` компилируется в host-симуляционном режиме
  (`-DYGG_CUDA_HOST_SIM`) прямо в юнит-тесты — точное тело ядра исполняется
  однопоточно, и его первые попадания обязаны совпасть с детерминированными
  золотыми векторами поиска (в CUDA-сборке эти три теста заменяются на
  `Cuda.RealDeviceSearch`: короткий живой поиск на видном устройстве, где
  каждое попадание перепроверяется хостовой адресацией);
* **симуляция OpenCL-ядра**: `opencl_kernels.cl` — тот же поиск на OpenCL C
  1.2 — также компилируется как хостовый C++ (прелюдия
  `opencl_host_sim.hpp`) прямо в юнит-тесты: каждый примитив .cl (арифметика
  поля, цепочки инверсий, пакетная инверсия Монтгомери, SHA-512, keygen,
  подсчёт нулей) фаззится побитово против oracle-проверенного хостового
  ядра, а симуляция ядра обязана воспроизвести те же детерминированные
  золотые первые попадания, что и симуляция CUDA; OpenCL-сборка добавляет
  `Opencl.RealDeviceSearch` (короткий живой поиск, каждое попадание
  перепроверяется хостовой адресацией) — отсюда 73 теста в CPU-сборке,
  71 с CUDA, 74 с OpenCL;
* **самотест устройства**: на `--gpu` и `--opencl` движок сначала вычисляет
  три вектора RFC 8032 *на устройстве* и отказывается стартовать при любом
  несовпадении;
* покрытие меряется gcovr (криптоядро 97–100%).

## Бенчмарки

Измерено на 24-поточном x86_64 десктопном CPU с RTX 3060 (gcc 15.2,
Meson release / `-O3`; строка gpu — из CUDA-сборки):

```
sha512(32B)      :   4.3 M хэшей/с  (1 поток)
ed25519 keygen   :  0.05 M ключей/с  (1 поток)
ed25519 keygen(b) : 0.08 M ключей/с  (1 поток, пакетно)
fe sqrt(u/v)     :  0.09 M оп/с     (1 поток)
cpu engine       :  1.08 M ключей/с  (24 потока)
gpu engine       :     25 M ключей/с  (RTX 3060, 28 SM)
```

OpenCL-сборка на той же машине добавляет строку `opencl engine`:
алгоритм и раскладка seed идентичны CUDA-бэкенду, но ядро JIT-компилируется
драйвером, а размер сетки — оценка: ожидайте немного ниже CUDA и
подбирайте `-B/--blocks`.

Один keygen — это >99% скалярного умножения на фиксированной базе: доля
SHA-512 ничтожна, и тюнинг одного хэша ничего не сдвинет. Инверсия поля —
второй по величине блок — оптимизирована оптом: `fe_invert` идёт по
стандартной цепочке сложений (254 возведения + 11 умножений), и оба движка
генерируют ключи пакетами по 16 с одной пакетной инверсией Монтгомери на
пакет (строка `ed25519 keygen(b)` в bench). Декодирование точек держит
собственную полноразмерную экспонентацию — строка `fe sqrt(u/v)` в bench
восстанавливает x из y в стиле ref10 по цене примерно одной одиночной
инверсии — и живёт вне пути keygen: она обслуживает round-trip тесты
декомпрессии и любые будущие verify-подобные нагрузки.
Само скалярное умножение —
comb radix-8: 32 окна по 8 бит, каждая запись предвычислена в форме
(y+x, y−x, 2dxy), одно смешанное сложение стоит 7 умножений поля — против
9 на 4-битное окно при 64 окнах, то есть 576 → 224 умножений на ключ. На
GPU поисковое ядро ставит каждую 256-элементную строку окна (30 КиБ) в
shared memory на весь блок, а число резидентных блоков на SM берётся из
occupancy-калькулятора (ограничено shared-памятью). Числа в этом разделе —
из текущей comb-сборки; стабильную скорость GPU даёт живой запуск с `-v`.
24 потока не дают 24× от одного: на SMT-десктопе пул занимает оба соседних
логических ядра, и арифметика, упирающаяся в АЛУ, получает ≈0.55×
эффективности на поток (измерено 1.08M/s против ≈1.9M/s в идеале).
Процессорное ядро остаётся простым и переносимым (26/25-битные
лимбы). С `-march=native` тот
же код обычно выигрывает ещё десятки процентов:

```bash
meson setup build-native -Dbuildtype=release -Dcpp_args="-march=native"
```

На GPU тот же keygen исполняется внутри постоянного ядра, одна линия на
поток; короткий срез bench выше (≈25 Mkeys/s) включает запуск и прогрев,
а живой поиск (`-v`) на той же RTX 3060 первого поколения держит
≈26 Mkeys/s — ×2.1 к ≈12.1 Mkeys/s сборки с пакетной инверсией и ×3.6 к
≈7.1 Mkeys/s, с которых началась кампания оптимизаций.

## Замечания о безопасности

* База seed на прогон берётся из CSPRNG ОС (`std::random_device`,
  `getrandom(2)` в Linux), но внутри прогона seed — последовательность
  счётчика, ровно как схема `++seed` старого инструмента. **Используйте одну
  пару ключей на прогон**; не собирайте несколько пар из одного запуска.
* Порог движка (`-m`) влияет только на то, *какие* попадания печатаются; он
  не меняет то, какие ключи существуют.
* Ключи не покидают процесс; попадания печатаются и нигде не сохраняются.

## Документация

Справка по API генерируется Doxygen прямо из исходников (каждый заголовок
несёт doc-комментарии `\file`/`\brief`) — локально:

```bash
meson compile -C build-meson docs        # -> build-meson/doxygen/html/index.html
cmake --build build --target docs       # та же цель в CMake-сборке
```

При каждом пуше в `main` CI перепубликовывает справку в ветку `gh-pages`
(GitHub Pages). Лендинг — `docs/mainpage.hpp`; шаблон конфигурации —
`docs/Doxyfile.in`.

## Качество кода

* **clang-tidy** — курируемый набор проверок в `.clang-tidy`; в hard-error
  входит `modernize-avoid-c-arrays`, так что возвращение `uint8_t addr[16]`
  валит линт. Локально: `meson compile -C build-meson clang-tidy` (или
  `scripts/run_clang_tidy.sh <builddir>`). У `kernels.cu` нет записи в
  compile_commands.json (nvcc запускается через custom_target), но его логика
  всё равно линтится через `tests/test_cuda.cpp`, включающий его в режиме
  host-симуляции.
* **Санитайзеры** — `meson compile -C build-meson test-sanitize` (или
  `scripts/test_sanitizers.sh`) собирает отдельную CPU-only копию с
  `-Db_sanitize=address,undefined` и гонит весь набор под AddressSanitizer +
  UndefinedBehaviorSanitizer.
* **Покрытие** — см. раздел CMake выше (gcovr, криптоядро 97–100%).
* **CI** (`.github/workflows/`) — на каждый push/PR: сборка и тесты CPU
  (Meson и CMake), настоящая nvcc-сборка CUDA (тесты устройства скипаются на
  CPU-only раннерах), clang-tidy, санитайзер-прогон и сборка Doxygen; теги
  `v*` дополнительно нарезают релиз с исходниками и переносимым CPU-бинарём.
  Добавьте self-hosted раннер с GPU в job `build-cuda` (или отдельный
  workflow), чтобы получать тесты устройства на реальном железе в CI.

## Стиль кода

Помимо проверок clang-tidy, в кодовой базе три соглашения:

* логические операторы пишутся `not` / `and` / `or` (альтернативные
  написания), никогда `!` / `&&` / `||`;
* буферы фиксированного размера — `std::array<uint8_t, N>` (или построенные
  на нём типы `Blob`), никогда C-массивы;
* строки — `std::string` / `std::string_view`, никогда `char`-буферы.

Криптоядро в `src/core/` дополнительно держится в подмножестве C++17
(без исключений, RTTI и аллокаций), чтобы те же заголовки компилировались и
как хостовой C++23, и как код устройства CUDA — см. `src/core/portable.hpp`.

## Благодарности и лицензии

* `yggdrasil-cpp-genkeys` (MIT, oldnick85) — предшественник, CPU-only майнер
  того же автора. Соглашения CLI, правила сравнения кандидатов,
  потокобезопасная очередь, Go-форматирование интервалов, схема seed-счётчика
  и набор золотых тест-векторов происходят оттуда.
* [yggdrasil-go](https://github.com/yggdrasil-network/yggdrasil-go) (LGPLv3,
  со специальным исключением — см. его файл LICENSE) — схема адресации
  Yggdrasil (`src/address/address.go`: AddrForKey / SubnetForKey),
  пере-реализованная здесь в `src/core/ygg_address.hpp`; эталонный вектор из
  его `address_test.go` используется в тестах.
* [googletest](https://github.com/google/googletest) (BSD-3-Clause) —
  тестовый фреймворк, подключён как внешняя зависимость: системный пакет при
  наличии, иначе зафиксированный v1.18.0, скачиваемый при конфигурировании
  (wrapdb-wrap в Meson / FetchContent в CMake) — ничего не вендорится.
  CLI-парсер написан руками и вовсе не содержит стороннего кода.
* Реализация ed25519/curve25519 в `src/core/` написана для этого проекта и
  валидирована по тест-векторам RFC 8032, PyNaCl-векторам и независимому
  big-integer-оракулу.

Проект лицензирован по MIT — см. [LICENSE](LICENSE).
