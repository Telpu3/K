import logging
import os
import joblib
import numpy as np
from telegram import Update, ReplyKeyboardMarkup, ReplyKeyboardRemove
from telegram.ext import (ApplicationBuilder, CommandHandler, MessageHandler, 
                          ContextTypes, ConversationHandler, filters)
from telegram.request import HTTPXRequest


# --- Загрузка моделей из папки ---
MODELS = {}
MODEL_NAMES_RU = {
    "LinearRegression": "Линейная регрессия",
    "MLP": "Нейросеть (MLP)",
    "DecisionTree": "Дерево решений",
    "RandomForest": "Случайный лес"
}

if os.path.exists("models"):
    for f in os.listdir("models"):
        if f.endswith("_latest.joblib"):
            name = f.split("_")[0]
            MODELS[MODEL_NAMES_RU.get(name, name)] = joblib.load(f"models/{f}")

TOKEN = os.getenv("TG_BOT_TOKEN")
if not TOKEN:
    raise RuntimeError("Не задана переменная окружения TG_BOT_TOKEN")
# Список полей и их названий
FIELDS = ["crim", "zn", "indus", "chas", "nox", "rm", "age", "dis", "rad", "tax", "ptratio", "black", "lstat"]
LABELS = {
    "crim": "Уровень преступности в районе [0 - 100]",
    "zn": "Доля жилой застройки (участки >25 соток) [0 - 100]",
    "indus": "Доля промышленных зон [0 - 30]",
    "chas": "Дом у реки? (1 - да, 0 - нет)",
    "nox": "Загрязнение воздуха (NOx) [0.3 - 0.9]",
    "rm": "Количество комнат в доме [3 - 10]",
    "age": "Процент старых домов (до 1940 г.) [0 - 100]",
    "dis": "Удаленность от деловых центров (миль) [1 - 13]",
    "rad": "Близость к крупным трассам (индекс) [1 - 24]",
    "tax": "Ставка налога на недвижимость [150 - 800]",
    "ptratio": "Количество учеников на 1 учителя [12 - 25]",
    "black": "Доля афроамериканцев (индекс) [0 - 400]",
    "lstat": "Процент малообеспеченного населения [1 - 40]",
}
SCENARIOS = {
    "🏠 Эконом-класс": [3.5, 0, 18.0, 0, 0.6, 5.0, 85.0, 2.5, 24, 666, 20.2, 350.0, 20.5],
    "🏡 Средний класс": [0.2, 0, 7.0, 0, 0.5, 6.2, 60.0, 4.5, 4, 307, 18.0, 390.0, 10.0],
    "🏰 Бизнес-класс": [0.01, 80, 2.0, 1, 0.4, 8.0, 15.0, 7.5, 2, 200, 14.0, 395.0, 3.0]
}
# --- Диапазоны допустимых значений для валидации ---
LIMITS = {
    "crim": (0, 100), "zn": (0, 100), "indus": (0, 30), "chas": (0, 1),
    "nox": (0.3, 0.9), "rm": (3, 10), "age": (0, 100), "dis": (1, 13),
    "rad": (1, 24), "tax": (150, 800), "ptratio": (12, 25), 
    "black": (0, 400), "lstat": (1, 40)
}
# Состояния диалога
ASKING_MODEL, ASKING_FIELDS, CHOOSING_SCENARIO_MODEL, CHOOSING_SCENARIO = range(4)

async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Привет! Я помогу спрогнозировать стоимость недвижимости (Boston Housing).\n\n"
        "👇 <b>Доступные команды:</b>\n"
        "/predict — Сделать прогноз\n"
        "/help — Справка\n"
        "/cancel — Отмена",
        parse_mode="HTML"
    )
async def help_command(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    help_text = (
        "📖 <b>Справка по боту</b>\n\n"
        "Этот бот предсказывает стоимость недвижимости на основе датасета Boston Housing.\n\n"
        "<b>Доступные команды:</b>\n"
        "/start — Приветствие\n"
        "/predict — Сделать прогноз (ручной ввод или готовые сценарии)\n"
        "/help — Показать эту справку\n"
        "/cancel — Отменить текущее действие\n\n"

        "<b>📋 Готовые сценарии:</b>\n"
        "Это заранее подготовленные наборы данных (эталонные объекты).\n"
        "Вы можете выбрать их, чтобы быстро посмотреть прогноз без ручного ввода всех 13 полей.\n\n"
        
        "1️⃣ <b>🏠 Эконом-класс</b>\n"
        "• Высокая преступность (3.5)\n"
        "• Мало комнат (5)\n"
        "• Старый дом (85%)\n"
        "• Высокий налог (666)\n"
        "• Плохая экология (0.6)\n"
        "<i>Прогноз: ~ $13,000 – $15,000</i>\n\n"
        
        "2️⃣ <b>🏡 Средний класс</b>\n"
        "• Средняя преступность (0.2)\n"
        "• 6 комнат\n"
        "• Возраст дома 60%\n"
        "• Средний налог (307)\n"
        "• Нормальная экология (0.5)\n"
        "<i>Прогноз: ~ $22,000 – $25,000</i>\n\n"
        
        "3️⃣ <b>🏰 Бизнес-класс</b>\n"
        "• Низкая преступность (0.01)\n"
        "• 8 комнат\n"
        "• Новый дом (15%)\n"
        "• Низкий налог (200)\n"
        "• Хорошая экология (0.4)\n"
        "• Дом у реки\n"
        "<i>Прогноз: ~ $40,000 – $50,000</i>\n\n"

        "<b>Как пользоваться:</b>\n"
        "1. Введи /predict.\n"
        "2. Выбери модель (или готовый сценарий).\n"
        "3. Если выбрал модель — введи 13 характеристик дома.\n"
        "4. Получи прогноз стоимости!\n\n"
        "<i>Совет: для быстрой проверки используй готовые сценарии (Эконом, Средний, Бизнес).</i>"
    )
    await update.message.reply_text(help_text, parse_mode="HTML")
async def predict_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    r2_dict = {
        "Линейная регрессия": "0.741",
        "Нейросеть (MLP)": "0.822",
        "Дерево решений": "0.729",
        "Случайный лес": "0.911"
    }
    # Создаем клавиатуру с моделями
    keyboard = [[f"{m} (R² = {r2_dict.get(m, '?')})"] for m in MODELS.keys()]
    keyboard.append(["📋 Готовые сценарии"]) 
    reply_markup = ReplyKeyboardMarkup(keyboard, one_time_keyboard=True, resize_keyboard=True)
    
    await update.message.reply_text("Шаг 1. Выбери модель или готовый сценарий:", reply_markup=reply_markup)
    return ASKING_MODEL

async def model_chosen(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    text = update.message.text

    if text == "📋 Готовые сценарии":
        r2_dict_local = {
            "Линейная регрессия": "0.741",
            "Нейросеть (MLP)": "0.822",
            "Дерево решений": "0.729",
            "Случайный лес": "0.911"
        }
        keyboard = [[f"{m} (R² = {r2_dict_local.get(m, '?')})"] for m in MODELS.keys()]
        reply_markup = ReplyKeyboardMarkup(keyboard, one_time_keyboard=True, resize_keyboard=True)
        await update.message.reply_text("Выбери модель для готового сценария:", reply_markup=reply_markup)
        return CHOOSING_SCENARIO_MODEL
    
    model = text.split(" (R²")[0].strip()
    if model not in MODELS:
        await update.message.reply_text("Пожалуйста, выбери модель из списка на клавиатуре!")
        return ASKING_MODEL
    
    ctx.user_data["model"] = model
    ctx.user_data["answers"] = {}
    ctx.user_data["idx"] = 0
    
    await update.message.reply_text(f"Модель: {model}.\n\nВведи {LABELS[FIELDS[0]]}:")
    return ASKING_FIELDS
async def scenario_model_chosen(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Сохраняем модель, которую выбрали для сценария, и показываем сценарии"""
    text = update.message.text
    model = text.split(" (R²")[0].strip()
    
    if model not in MODELS:
        await update.message.reply_text("Пожалуйста, выбери модель из списка!")
        return CHOOSING_SCENARIO_MODEL
        
    ctx.user_data["scenario_model"] = model
    
    # Показываем сценарии
    keyboard = [[name] for name in SCENARIOS.keys()]
    reply_markup = ReplyKeyboardMarkup(keyboard, one_time_keyboard=True, resize_keyboard=True)
    await update.message.reply_text(f"Модель: {model}.\nТеперь выбери сценарий:", reply_markup=reply_markup)
    return CHOOSING_SCENARIO

async def scenario_chosen(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Делаем прогноз для выбранного сценария и модели"""
    text = update.message.text
    if text not in SCENARIOS:
        await update.message.reply_text("Пожалуйста, выбери сценарий из списка!")
        return CHOOSING_SCENARIO
        
    model_name = ctx.user_data.get("scenario_model", "Случайный лес")
    import pandas as pd
    x = pd.DataFrame([SCENARIOS[text]], columns=FIELDS)    
    pred = MODELS[model_name].predict(x)[0]
    
    await update.message.reply_text(
        f"🏠 Сценарий: {text}\n"
        f"Модель: {model_name}\n"
        f"💰 Прогноз стоимости: ${pred * 1000:,.0f} ({pred:.2f} тыс. $)\n\n"
        f"Введи /predict для нового прогноза."
    )
    return ConversationHandler.END
async def ask_next(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip().replace(",", ".")
    idx = ctx.user_data["idx"]
    key = FIELDS[idx]
    
    try:
        val = float(text)
        min_val, max_val = LIMITS.get(key, (-float('inf'), float('inf')))
        if not (min_val <= val <= max_val):
            await update.message.reply_text(
                f"❌ Ошибка! Поле «{LABELS[key]}» должно быть от {min_val} до {max_val}.\n"
                f"Ты ввел: {val}.\n\nПопробуй еще раз:"
            )
            return ASKING_FIELDS
        ctx.user_data["answers"][key] = val
    except ValueError:
        await update.message.reply_text(f"Нужно ввести число! Повтори для «{LABELS[key]}»:")
        return ASKING_FIELDS

    idx += 1
    ctx.user_data["idx"] = idx
    
    if idx < len(FIELDS):
        await update.message.reply_text(f"Введи {LABELS[FIELDS[idx]]}:")
        return ASKING_FIELDS

    # Все данные собраны, делаем прогноз
    model_name = ctx.user_data["model"]
    import pandas as pd
    x = pd.DataFrame([[ctx.user_data["answers"][k] for k in FIELDS]], columns=FIELDS)
    pred = MODELS[model_name].predict(x)[0]
    
    await update.message.reply_text(
        f"🏠 Прогноз стоимости дома:\n${pred * 1000:,.0f} ({pred:.2f} тыс. $)\n\n"
        f"Введи /predict для нового прогноза."
    )
    return ConversationHandler.END

async def cancel(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Отменено. /predict — начать заново.")
    return ConversationHandler.END

def main():
    proxy_url = "socks5://127.0.0.1:10808"
    
    # Создаем запросы с прокси
    request = HTTPXRequest(proxy=proxy_url)
    
    app = (ApplicationBuilder()
           .token(TOKEN)
           .request(request)             # для обычных запросов 
           .get_updates_request(request) # для получения сообщений
           .build())
    
    conv = ConversationHandler(
        entry_points=[
            CommandHandler("predict", predict_start),
        ],
        states={
            ASKING_MODEL: [MessageHandler(filters.TEXT & ~filters.COMMAND, model_chosen)],
            ASKING_FIELDS: [MessageHandler(filters.TEXT & ~filters.COMMAND, ask_next)],
            CHOOSING_SCENARIO_MODEL: [MessageHandler(filters.TEXT & ~filters.COMMAND, scenario_model_chosen)],
            CHOOSING_SCENARIO: [MessageHandler(filters.TEXT & ~filters.COMMAND, scenario_chosen)]
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(conv)
    app.add_handler(CommandHandler("help", help_command))

    async def unknown_message(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text(
            "Я не понимаю эту команду. 🤔\n\n"
            "Пожалуйста, используй:\n"
            "/predict — для прогноза\n"
            "/help — для справки"
        )
    
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, unknown_message))
    
    print("Бот успешно запущен! Иди в телеграм и напиши своему боту.")
    app.run_polling()

if __name__ == "__main__":
    main()