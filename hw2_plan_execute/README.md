# ДЗ2: Plan-and-Execute з persistence, Agentic RAG та HITL

## 1. Опис проєкту

Туристичний агент у LangGraph складає план із кроків, виконує його крок за кроком і після кожного кроку
вирішує, чи продовжувати план, змінити його залишок або завершити. Стан зберігається у файлі SQLite
(`agent_state.db`), тому виконання можна продовжити з того самого місця після перезапуску процесу.
База знань зберігається в ChromaDB, а ризикова дія `book_hotel` виконується лише після підтвердження людини
через `interrupt()`.

Проєкт продовжує ДЗ1 (`hw1_react_agent/`): чотири доменні tools (погода, пам'ятки, транспорт, бюджет)
перенесено з ДЗ1 з тими самими Pydantic-схемами. Додано бронювання, базу знань і HITL.

## 2. Архітектура

### 2.1. Граф

```mermaid
flowchart LR
    START --> planner
    planner -->|план є| executor
    planner -->|план порожній| END1([END])
    executor -->|звичайний tool або текст| replanner
    executor -->|book_hotel: ризикова дія| approval
    approval -->|рішення людини, результат кроку| replanner
    replanner -->|continue / replan| executor
    replanner -->|finish| END2([END])
```

| Вузол | Що робить | Режим LLM |
|---|---|---|
| `planner` | Складає `Plan` (goal + steps) з початкового запиту | `with_structured_output(Plan)` |
| `executor` | Виконує **один** поточний крок. LLM сама обирає tool і його аргументи | `bind_tools(ALL_TOOLS)` |
| `approval` | Викликає `interrupt()` перед `book_hotel`, після рішення людини виконує або відхиляє дію | без LLM |
| `replanner` | Після кроку повертає `ReplanDecision`: `continue`, `replan` (змінює залишок) або `finish` | `with_structured_output(ReplanDecision)` |

Executor виконує лише звичайні tools одразу. Ризикові tools він не викликає: записує `pending_action`,
і граф переходить у `approval`. Вузол `approval` починається з `interrupt()` і до нього не має побічних
ефектів, тому повторний запуск вузла під час `resume` безпечний.

### 2.2. Стан (`PlanExecuteState`)

| Поле | Тип | Призначення |
|---|---|---|
| `messages` | `list[BaseMessage]` (додається) | журнал повідомлень для користувача |
| `task` | `str` | початковий запит; executor бачить його разом із кроком |
| `goal`, `plan` | `str`, `list[str]` | ціль і поточний план |
| `current_step` | `int` | індекс наступного кроку (0-based) |
| `results` | `list[str]` | результати виконаних кроків |
| `completed`, `final_answer` | `bool`, `str \| None` | ознака завершення і підсумок replanner |
| `pending_action` | `dict \| None` | ризикова дія, що чекає підтвердження |
| `executions`, `replans` | `int` | лічильники для запобіжників |

### 2.3. Structured outputs

```python
class Plan(BaseModel):
    goal: str = Field(description="Головна ціль задачі одним реченням")
    steps: list[str] = Field(description="Упорядкований список кроків (2–5) з орієнтовним інструментом у дужках")

class ReplanDecision(BaseModel):
    action: Literal["continue", "replan", "finish"] = Field(description="...")
    updated_steps: Optional[list[str]] = Field(default=None, description="НОВІ залишкові кроки (лише для replan)")
    reasoning: str = Field(description="Коротке пояснення рішення українською")
```

Під час `replan` виконаний префікс плану зберігається, а змінюється лише залишок:
`plan = plan[:current_step] + updated_steps`.

### 2.4. Tools

| Tool | Вхідні поля (Pydantic) | Валідація | Ризик |
|---|---|---|---|
| `get_weather` | `city`, `days` (1–7) | назва без цифр, мін. 2 символи, діапазон днів | немає |
| `get_attractions` | `city`, `category` (`culture`/`nature`/`food`/`all`) | місто, допустима категорія | немає |
| `calculate_budget` | `days` (1–30), `travelers_count` (1–10), `travel_class` | діапазони, допустимий клас | немає |
| `find_transport` | `origin`, `destination`, `transport_type` | міста, різні точки відправлення і прибуття, тип | немає |
| `search_knowledge` | `query` (мін. 3 символи) | довжина запиту | немає (читання з бази знань) |
| `book_hotel` | `hotel_name`, `check_in` (дата), `nights` (1–30), `total_cost_eur` (0–10 000) | усі поля | **так: HITL** |

Помилки валідації не зупиняють граф: `run_tool_call()` повертає їх як текст у результат кроку,
і replanner бачить помилку.

### 2.5. Запобіжники

| Константа | Значення | Що обмежує |
|---|---|---|
| `MAX_PLAN_STEPS` | 5 | довжина плану |
| `MAX_EXECUTIONS` | 10 | кількість викликів executor (цикл executor ↔ replanner) |
| `MAX_REPLANS` | 3 | кількість перепланувань |

## 3. Інструкція запуску

```powershell
cd hw2_plan_execute
python -m pip install -r requirements.txt
python -m pytest -q                 # 48 тестів; LLM у тестах офлайн-заглушка
python demo.py all                  # усі сценарії в одному процесі
```

Перевірка persistence з перезапуском процесу:

```powershell
python demo.py persist-start        # процес 1: зупиняється посередині плану і завершується
python demo.py persist-resume       # процес 2: відновлює стан із agent_state.db і завершує план
```

Окремі сценарії: `plan`, `threads`, `rag`, `hitl`.

### Вибір LLM-провайдера

Провайдер визначається за змінними середовища або змінними середовища. Обраний провайдер та ллм логуються

| Змінна | Провайдер | Модель за замовчуванням |
|---|---|---|
| `USE_OFFLINE_LLM=1` | офлайн-заглушка (тести, без мережі) | — |
| `GOOGLE_API_KEY` | Google Gemini | `GEMINI_MODEL` = `gemini-3.8-flash` |
| `OPENAI_API_KEY` | OpenAI | `OPENAI_MODEL` = `gpt-5.2` (`OPENAI_BASE_URL` — опційно) |
| `OPENROUTER_API_KEY` | OpenRouter (OpenAI-сумісний шлюз) | `OPENROUTER_MODEL` = `google/gemini-3.8-flash` |
| `MISTRAL_API_KEY` | Mistral | `MISTRAL_MODEL` (потрібен `langchain-mistralai`) |
| `OLLAMA_MODEL` | Ollama | (потрібен `langchain-ollama`) |

Без жодного ключа запускається офлайн-заглушка, і в консолі з'являється попередження про це.

## 4. База знань (Agentic RAG)

Колекція `travel_knowledge` у ChromaDB (`chroma_db/`, `PersistentClient`) містить 11 документів
доменної області «подорожі». Це довідкові тексти англійською мовою, 3–4 речення кожен:

| id | Тема | Зміст |
|---|---|---|
| `visa-schengen-90-days` | visa | безвізовий режим для громадян України: 90 днів з кожних 180 |
| `insurance-eu-medical` | insurance | страхування для Шенгену: покриття від 30 000 EUR |
| `paris-eiffel-tower` | attractions | графік і ціни квитків на Ейфелеву вежу |
| `paris-louvre-museum` | attractions | Лувр: вихідний у вівторок, квиток, поради |
| `paris-metro-transport` | transport | 16 ліній метро, денний проїзний |
| `paris-best-season` | planning | сезонність і розпродажі |
| `paris-accommodation-prices` | budget | орієнтовні ціни на проживання |
| `paris-safety-pickpockets` | safety | кишенькові крадії та поради з безпеки |
| `ukraine-train-kyiv-lviv` | transport | міжміський транспорт Київ — Львів |
| `packing-documents` | planning | копії документів, контакти консульства |
| `hotel-cancellation-policy` | booking | гнучкі та неповернені тарифи |

Ціни та години роботи орієнтовні. Перед поїздкою їх потрібно перевірити на офіційних сайтах.

**Чому англійська.** Embedding-модель ChromaDB за замовчуванням (`all-MiniLM-L6-v2`) навчена переважно
англійською. Ми перевірили два варіанти на попередньому наборі з 10 документів (див. розділ 8).

Інструмент `search_knowledge` повертає три найрелевантніших документи з ідентифікатором і оцінкою
`релевантність = 1 − cosine distance`. Його docstring пояснює LLM, коли його обирати (довідкові факти)
і коли не обирати (погода, бюджет, рейси, бронювання). Також docstring вимагає англійський запит.

## 5. Ризикова дія та HITL

`book_hotel` (бронювання фінансове й незворотне) виконується лише після підтвердження людини.

```text
executor ──► LLM обирає book_hotel(...)
   │         перевіряє аргументи за схемою ДО паузи:
   │           невалідні → помилка записується в результат кроку, паузи немає
   │           валідні   → записує pending_action, граф НЕ викликає tool
   ▼
approval ──► interrupt({"tool": "book_hotel", "args": {...}, "step": 1, ...})
   │         граф зупинився; стан у SQLite; app.get_state(config) показує payload
   ▼
людина ──► Command(resume={"decision": "approve" | "edit" | "reject", ...})
   │
   ├─ approve → tool виконується з початковими аргументами   → статус approved
   ├─ edit    → tool виконується зі зміненими полями          → статус edited
   │           (якщо змінені поля порушують схему → invalid, tool НЕ виконується)
   └─ reject  → tool НЕ виконується, записується відмова      → статус rejected
   ▼
replanner ──► бачить результат кроку (включно з відмовою) і вирішує: continue, replan або finish
```

Приклад payload, який бачить людина:

```python
{
    "type": "approval_request",
    "step": 1,
    "step_description": "Забронювати готель у Париж на 3 ночі (інструмент: book_hotel, ризикова дія)",
    "tool": "book_hotel",
    "args": {"hotel_name": "Hotel Paris Centre", "check_in": "2027-03-10", "nights": 3, "total_cost_eur": 240.0},
}
```

Відповідь людини, що не належить до `approve`/`edit`/`reject`, трактується як відмова (безпечний режим за замовчуванням).
Для сумісності з прикладом курсу приймається також `{"approved": True/False}`.

## 6. Persistence

- `SqliteSaver` працює з файлом `agent_state.db` (`sqlite3.connect(..., check_same_thread=False)`), а не з `:memory:`.
- `thread_id` визначає сесію. Кожен thread має власний стан і власний HITL-паузу.
- Прогін викликається з `durability="sync"`: стан записується до наступного вузла, тому після зупинки
  (або падіння процесу) відновлення починається з останнього завершеного вузла.
- Зупинка посередині плану: `stream_until_executor_steps(app, config, inputs, stop_after=2)` перериває стрім
  після другого кроку executor. Стан у файлі: `next = ('replanner',)`.

## 7. Результати прогону

Живий прогін: `demo.py` з провайдером `OpenRouter (google/gemini-3.8-flash)`. Persistence-сценарій запущено
двома окремими процесами Python. Повний вивід лежить у `demo_log.txt`. Файл `agent_state.db` містить
9 потоків (`plan-simple`, `plan-medium`, `plan-complex`, `trip-042`, `trip-A`, `trip-B`, `hitl-approve`,
`hitl-edit`, `hitl-reject`) по 7–11 чекпойнтів на потік (усього 80). Файл створено з нуля: кожен сценарій
запущено окремим процесом `demo.py <сценарій>` у порядку plan, persist-start, persist-resume, threads, rag, hitl.

### 7.1. Plan-and-Execute (Завдання 1)

| Задача | Кроків у плані | Виконано executor | Перепланувань | Викликані tools |
|---|---|---|---|---|
| простий: погода у Львові на 2 дні | 2 | 2 | 0 | `get_weather` × 2 |
| середній: 3-денна поїздка до Львова | 3 | 3 | 0 | `get_weather`, `get_attractions`, `calculate_budget` |
| складний: Париж на 4 дні з базою знань | 4 | 4 | 0 | `get_weather`, `get_attractions`, `search_knowledge`, `calculate_budget` |

Усі три задачі завершено з підсумком replanner. Планувальник повернув `Plan` для кожної задачі без помилок парсингу.

### 7.2. Persistence і відновлення (Завдання 2)

- **Процес 1** (`persist-start`): потік `trip-042`, зупинено після 2 з 4 кроків executor.
  У файлі збережено `next = ('replanner',)`, `current_step = 2`, два результати. Процес завершився.
- **Процес 2** (`persist-resume`, новий запуск Python): стан відновлено з `agent_state.db`
  (ті самі `current_step = 2` і два результати). `invoke(None, config)` виконав кроки 3 і 4. Результат: 4 з 4.
- **Незалежність thread_id**: `trip-A` (3 кроки) і `trip-B` (2 кроки) зупинено після першого кроку.
  Після завершення `trip-A` стан `trip-B` лишився `current_step = 1` (не змінився). Потім `trip-B` завершено 2 з 2.

### 7.3. Agentic RAG (Завдання 3)

Десять одноетапних запитів без планувальника, LLM обирає tool сама:

| Очікуваний tool | Обраний LLM | Збіг |
|---|---|---|
| `search_knowledge` × 5 (правила безвізу, страхування, квитки на Ейфелеву вежу, Лувр, безпека в Парижі) | `search_knowledge` × 5 | 5 з 5 |
| `get_weather`, `calculate_budget`, `get_attractions`, `find_transport`, `book_hotel` | так само | 5 з 5 |

**Збіг з очікуваним вибором: 10 з 10.** LLM сама сформулювала англійський запит до бази, як вимагає docstring,
наприклад `Louvre opening hours Tuesday` і `Schengen visa minimum travel insurance coverage`.
Релевантність топ-результату для запиту про безвіз: 0.66 у плані та 0.66 у відновленому прогоні.
Набір із 10 запитів написано мною, він невеликий. Тому 10 з 10 показує, що вибір працює на цих випадках,
але не дає оцінки на широкому наборі.

### 7.4. HITL: approve / edit / reject (Завдання 4)

Перед кожним рішенням граф зупинявся на `interrupt()`. Payload містив `tool = book_hotel`, аргументи і номер кроку.
Реєстр бронювань до рішення був порожній у всіх трьох сценаріях.

| Сценарій | Відповідь людини | Статус кроку | Бронювань після рішення |
|---|---|---|---|
| approve | `{"decision": "approve"}` | `book_hotel [approved]` → `BK-0001`, 3 ночі | 1 |
| edit | `{"decision": "edit", "args": {"nights": 2, "total_cost_eur": 160.0}}` | `book_hotel [edited]` → `BK-0001`, 2 ночі | 1 |
| reject | `{"decision": "reject", "reason": "Бюджет перевищено..."}` | `book_hotel [rejected]` → ВІДХИЛЕНО ЛЮДИНОЮ | 0 |

У сценарії reject дію не виконано. Replanner зробив один replan: додав крок пошуку дешевших варіантів,
а потім завершив задачу з поясненням (див. розділ 8.3).

## 8. Аналіз результатів

### 8.1. Що працює

- **Structured outputs.** Planner повертає `Plan` (goal + steps), replanner повертає `ReplanDecision`. У живих прогонах
  помилок парсингу не було.
- **Вибір tools.** Executor викликає правильний tool для кроку, включно з `search_knowledge` для довідкових питань.
- **Persistence між процесами.** Другий процес продовжив план із того самого місця за thread_id.
- **HITL.** Граф зупиняється до `book_hotel`, а approve, edit і reject поводяться за специфікацією.

### 8.2. Що знайшли й виправили під час прогону

**Executor не бачив параметрів задачі.** У першому живому прогоні HITL-сценарію planner записав крок без дат і ночей.
Executor отримував лише текст кроку, тому в першій спробі повідомив, що бракує назви готелю й точної вартості,
а в другій, що бракує дати заїзду. `book_hotel` він не викликав.
Це було правильно за його промптом «не вигадуй параметрів», але сам сценарій не дійшов до `interrupt()`.
Виправлення: у стан додано поле `task` (початковий запит), executor отримує його разом з кроком,
а planner отримує правило переносити конкретні параметри в кожен крок. Після цього пауза `interrupt()` відбулася.
Тест `test_executor_receives_original_request_with_step` перевіряє лише, що `task` зберігається в стані.
Сама поведінка перевірена живим прогоном.

**Ризикова дія йшла в HITL без перевірки схеми.** Під час рев'ю після прогону знайдено, що executor передавав
до `interrupt()` аргументи, які не проходили `BookingInput`. Людина могла схвалити дію, яка однаково впала б на
валідації, а статус кроку показував би `approved`. Виправлення: executor перевіряє аргументи через
`check_tool_args()` до паузи і записує помилку як результат кроку. Правка людини теж перевіряється перед виконанням:
невалідна правка дає статус `invalid`, і дію не виконано. У живих прогонах такої ситуації не було, тому
поведінку перевірено тестами `test_check_tool_args_*`, `test_invalid_risky_call_never_reaches_approval`
і `test_invalid_edit_is_not_executed`.

### 8.3. Обмеження, які видно у логах

- **Replanner переплановував лише в одній з дев'яти задач: reject-сценарій (`перепланувань: 1`).** В інших
  восьми задачах кожен крок завершувався `continue` або `finish`. Тож гілка `replan` у живому прогоні
  перевірена одним випадком, а офлайн-тест покриває її детерміновано.
- **Альтернатива після відмови обмежена наявними tools.** Replanner написав крок пошуку готелів з інструментом
  `search_hotels`, якого немає в проєкті. Executor обрав `search_knowledge` і отримав документ про ціни на проживання,
  а не результат пошуку готелів. Після відмови replanner спершу запропонував альтернативу, а потім завершив задачу
  з поясненням. Щоб уникнути вигаданих інструментів, варто перелічити доступні tools у `REPLANNER_PROMPT`.
- **Planner дублює виклики.** Для запиту «погода на 2 дні» він створив два кроки `get_weather` (день 1 і день 2),
  хоча один виклик із `days=2` покриває обидва.
- **Зайві кроки.** У всіх трьох HITL-сценаріях planner перед бронюванням додав крок `calculate_budget`.
  Це не ризикова дія, тож HITL не впливає, але крок зайвий.

### 8.4. Embedding-модель і мова бази знань

Попередні заміри на прототипі з 10 документів (до фінального набору з 11 документів, тексти змінено):

| Варіант | Запитів | Правильний топ-1 | Примітка |
|---|---|---|---|
| Український KB, українські запити | 4 | 1 з 4 | «віза для українців» повернула документ про потяг |
| Англійський KB, українські запити | 5 | 1 з 5 | відстані до топ-1 від 0.75 до 0.89, тобто нерелевантно |
| Англійський KB, англійські запити | 6 | 5 з 6 | промах: запит про безпеку, правильний документ другий |

Тому база англійською, а `search_knowledge` вимагає англійський запит. У живому прогоні LLM це виконала сама.

### 8.5. Межі висновків

- Тести (48 штук) працюють на `OfflineScriptedLLM`. Вони перевіряють граф, стан, HITL і persistence,
  але не якість міркувань реальної моделі.
- Живий прогін зроблено один раз на сценарій, без повторів. Результати одиничні, а модель на OpenRouter може змінитися.
- Запобіжники `MAX_EXECUTIONS` і `MAX_REPLANS` у живих прогонах не спрацювали.
- Час і витрати токенів прогону не вимірювались.

## 9. Структура файлів

```text
hw2_plan_execute/
├── tools.py          # 4 доменні tools (з ДЗ1) + book_hotel, валідація, run_tool_call
├── knowledge.py      # ChromaDB, 11 документів, search_knowledge
├── plan_execute.py   # Plan, ReplanDecision, стан, граф planner/executor/approval/replanner
├── hitl.py           # політика ризикових дій, interrupt(), approve/edit/reject
├── llm.py            # вибір провайдера з .env і офлайн-заглушка для тестів
├── logger.py         # логування з мітками часу (для plan_execute.py і demo.py)
├── demo.py           # сценарії: plan, persist-start/resume, threads, rag, hitl, all
├── tests/            # 48 тестів: tools, knowledge, plan_execute, hitl, persistence, logger
├── agent_state.db    # SQLite зі збереженим станом (створює demo.py)
├── chroma_db/        # індекс ChromaDB (створює knowledge.py)
├── demo_log.txt      # вивід live-прогону demo.py
├── pytest.ini, requirements.txt
└── README.md
```

## 10. Обмеження

- Executor виконує один виклик LLM на крок. Якщо модель потребує кількох послідовних tools
  у межах одного кроку, це вирішує replanner через наступний крок.
- Якщо в одній відповіді executor є кілька tool calls і серед них ризикова дія, звичайні виклики перед нею
  виконуються, а виклики після неї відкладаються (їх назви видно в результаті кроку).
- Офлайн-заглушка перевіряє граф, стан і HITL, але її рішення — це правила за ключовими словами,
  а не оцінка якості LLM. Якість міркування оцінювалась лише на живих прогонах (розділ 7).
- Дані про погоду, пам'ятки, рейси та бронювання демонстраційні. Реального бронювання не відбувається.
- Реєстр бронювань `BOOKING_LEDGER` зберігається в пам'яті процесу. SQLite зберігає стан графа,
  але не зовнішню дію, тому після перезапуску реєстр порожній.
