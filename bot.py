import logging
import os
import joblib
import numpy as np
from telegram import Update, ReplyKeyboardMarkup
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
    "crim": "Преступность (доля)",
    "zn": "Жилая застройка (>25k)",
    "indus": "Нежилые acres (доля)",
    "chas": "Граничит с рекой (0/1)",
    "nox": "Концентрация NOx",
    "rm": "Среднее число комнат",
    "age": "Дома до 1940 г. (%)",
    "dis": "До центров (миль)",
    "rad": "Доступность трасс (1-24)",
    "tax": "Налог (на $10,000)",
    "ptratio": "Ученик/учитель (чел.)",
    "black": "Доля black (индекс)",
    "lstat": "Нижний статус (%)",
}

# Состояния диалога
ASKING_MODEL, ASKING_FIELDS = range(2)

async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Привет! Я помогу спрогнозировать стоимость недвижимости (Boston Housing).\n"
        "Введи /predict чтобы начать."
    )

async def predict_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    r2_dict = {
        "Линейная регрессия": "0.741",
        "Нейросеть (MLP)": "0.822",
        "Дерево решений": "0.729",
        "Случайный лес": "0.911"
    }
    # Создаем клавиатуру с моделями
    keyboard = [[f"{m} (R² = {r2_dict.get(m, '?')})"] for m in MODELS.keys()]
    reply_markup = ReplyKeyboardMarkup(keyboard, one_time_keyboard=True, resize_keyboard=True)
    
    await update.message.reply_text("Шаг 1. Выбери модель для прогноза:", reply_markup=reply_markup)
    return ASKING_MODEL

async def model_chosen(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    model = text.split(" (R²")[0].strip()
    
    if model not in MODELS:
        await update.message.reply_text("Пожалуйста, выбери модель из списка на клавиатуре!")
        return ASKING_MODEL
    
    ctx.user_data["model"] = model
    ctx.user_data["answers"] = {}
    ctx.user_data["idx"] = 0
    
    await update.message.reply_text(f"Модель: {model}.\n\nВведи {LABELS[FIELDS[0]]}:")
    return ASKING_FIELDS

async def ask_next(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip().replace(",", ".")
    idx = ctx.user_data["idx"]
    key = FIELDS[idx]
    
    try:
        val = float(text)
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
    x = np.array([[ctx.user_data["answers"][k] for k in FIELDS]])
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
    # Указываем боту использовать локальный прокси Happ
    # Используем IP 127.0.0.1 (так как бот запущен на этом же ПК)
    proxy_url = "socks5://127.0.0.1:10808"
    
    # Создаем запросы с прокси
    request = HTTPXRequest(proxy=proxy_url)
    
    app = (ApplicationBuilder()
           .token(TOKEN)
           .request(request)             # для обычных запросов (отправка сообщений)
           .get_updates_request(request) # для получения сообщений (очень важно!)
           .build())
    
    # --- Дальше твой код без изменений ---
    conv = ConversationHandler(
        entry_points=[CommandHandler("predict", predict_start)],
        states={
            ASKING_MODEL: [MessageHandler(filters.TEXT & ~filters.COMMAND, model_chosen)],
            ASKING_FIELDS: [MessageHandler(filters.TEXT & ~filters.COMMAND, ask_next)]
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )
    
    app.add_handler(CommandHandler("start", start))
    app.add_handler(conv)
    
    print("Бот успешно запущен! Иди в телеграм и напиши своему боту.")
    app.run_polling()

if __name__ == "__main__":
    main()