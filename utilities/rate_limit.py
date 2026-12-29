"""
Request limits. Each signed-in user has their own; requests without a sign-in are
counted by network address.

Counts are kept in memory, so they are per worker and restart with the app.
"""
from flask import request, session
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from utilities.auth_utility import JWT_SECRET_KEY, verify_token


def rate_limit_key():
    """
    Who a request counts against. Only a verified token or session names a user, so a
    caller cannot get a new allowance, or use up someone else's, by inventing an ID.
    """
    parts = request.headers.get('Authorization', '').split()
    if len(parts) == 2 and parts[0].lower() == 'bearer':
        token = verify_token(parts[1], JWT_SECRET_KEY)
        user_id = token.get('user_id') if token else None
    else:
        user_id = session.get('_user_id')  # Flask-Login's key, set at admin login
    return f'user:{user_id}' if user_id else f'address:{get_remote_address()}'


limiter = Limiter(key_func=rate_limit_key, default_limits=['2000 per day', '400 per hour'])


def _account_key():
    data = request.get_json(silent=True) if request.is_json else request.form
    email = data.get('email') if hasattr(data, 'get') else None
    return f'{get_remote_address()} {str(email).strip().lower()}'


def limit_failed_logins(is_failure):
    """
    Limit password guessing on a login route. Only failed logins count: 10 for one
    account from one address, and 100 from one address, since a hospital's staff may
    all share an address.

    Args:
        is_failure: takes the response and returns True if the login failed
    """
    def decorator(view):
        for limit, key in (('10 per 15 minutes', _account_key), ('100 per hour', get_remote_address)):
            view = limiter.limit(limit, key_func=key, methods=['POST'], deduct_when=is_failure,
                                 override_defaults=False)(view)
        return view
    return decorator
