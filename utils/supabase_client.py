import os
from functools import lru_cache

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()


class MissingSupabaseConfig(ValueError):
    pass


@lru_cache
def get_client(*, audit=False):
    key_name = "SUPABASE_PUBLISHABLE_KEY"
    if audit and os.getenv("SUPABASE_SERVICE_ROLE_KEY"):
        key_name = "SUPABASE_SERVICE_ROLE_KEY"

    for name in ("SUPABASE_URL", key_name):
        if not os.getenv(name):
            raise MissingSupabaseConfig(f"Set {name} in the project .env or process environment.")
    return create_client(os.environ["SUPABASE_URL"], os.environ[key_name])
