"""add_sample_queued_at

Run this BEFORE deploying the code that uses the column. The old code ignores the
column, but the new code fails on every sample query without it.

Revision ID: b41d7c2e9a50
Revises: 6ca7ef333ec7
Create Date: 2026-12-29

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'b41d7c2e9a50'
down_revision = '6ca7ef333ec7'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('samples', sa.Column('queued_at', sa.DateTime(), nullable=True))


def downgrade():
    op.drop_column('samples', 'queued_at')
