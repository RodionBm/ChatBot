import logging
import time

import requests

from Bot import TelegramBot

PIPELINE_PATH = "pipe.pkl"
RETRY_DELAY_SECONDS = 5

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def handle_update(bot, update):
    message = update.get("message")
    if not message:
        return  # edited messages, channel posts, etc.
    chat_id = message["chat"]["id"]
    try:
        bot.choose_reply(message, chat_id)
    except Exception:
        log.exception("Failed to handle update %s", update.get("update_id"))
        bot.send_message("Something went wrong while processing your message.", chat_id)


def main():
    bot = TelegramBot(PIPELINE_PATH)
    log.info("Bot started, polling for updates")
    update_id = None
    while True:
        try:
            response = bot.get_updates(offset=update_id)
        except (requests.RequestException, ValueError):
            log.exception("Polling failed, retrying in %ss", RETRY_DELAY_SECONDS)
            time.sleep(RETRY_DELAY_SECONDS)
            continue
        if not response.get("ok"):
            log.error("Telegram API error: %s", response.get("description"))
            time.sleep(RETRY_DELAY_SECONDS)
            continue
        for update in response["result"]:
            # Advance the offset first so one bad update can't be redelivered forever.
            update_id = update["update_id"]
            try:
                handle_update(bot, update)
            except Exception:
                log.exception("Unexpected error on update %s", update_id)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("Bot stopped")
