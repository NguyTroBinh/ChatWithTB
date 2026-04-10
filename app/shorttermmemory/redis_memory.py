import redis
import json
from app.config import REDIS_HOST, REDIS_PORT, REDIS_DB, REDIS_PASSWORD, REDIS_MAX_MESSAGES

class ShortTermMemoryService:
    def __init__(self, host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, password=REDIS_PASSWORD, max_message=REDIS_MAX_MESSAGES):
        self.redis_client = redis.Redis(
            host=host,
            port=port,
            db=db,
            password=password,
            decode_responses=True,
            socket_timeout=5,
            socket_connect_timeout=5,
        )
        self.max_msg = max_message

    def _generate_key(self, tenant_id, user_id):
        return f"chat_history:{tenant_id}:{user_id}"

    def add_msg(self, tenant_id, user_id, role, content):
        key = self._generate_key(tenant_id, user_id)
        msg = json.dumps({"role": role, "content": content}, ensure_ascii=False)
        self.redis_client.rpush(key, msg)
        if self.redis_client.llen(key) > self.max_msg:
            self.redis_client.ltrim(key, -self.max_msg, -1)

    def get_history(self, tenant_id, user_id, limit=20):
        key = self._generate_key(tenant_id, user_id)
        raw_history = self.redis_client.lrange(key, -limit, -1)
        return [json.loads(msg) for msg in raw_history]

    def clear_history(self, tenant_id, user_id):
        key = self._generate_key(tenant_id, user_id)
        self.redis_client.delete(key)