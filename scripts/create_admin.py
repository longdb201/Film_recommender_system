"""Create an administrator account, or promote an existing account to ADMIN.

Usage:
    python -m scripts.create_admin --email admin@example.com --password 'S3cret-pass'
    python -m scripts.create_admin --email someone@example.com --promote
"""

import argparse

from src.core.database import SessionLocal
from src.repositories.account_repository import AccountRepository
from src.services.auth_service import AuthService


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--email", required=True)
    parser.add_argument("--password", help="required when creating a new account")
    parser.add_argument("--display-name", default="Administrator")
    parser.add_argument("--promote", action="store_true", help="only change the role of an existing account")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        email = args.email.strip().lower()
        account = AccountRepository(db).get_by_email(email)
        if account is None:
            if args.promote or not args.password:
                raise SystemExit(f"No account for {email}; pass --password to create it")
            account = AuthService(db).register(email=email, password=args.password,
                                               display_name=args.display_name)
        account.role = "ADMIN"
        db.commit()
        print(f"{email} (user_id={account.user_id}) is now ADMIN")
    finally:
        db.close()


if __name__ == "__main__":
    main()
