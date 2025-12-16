#!/bin/bash
celery -A app.tasks.celery worker --loglevel=info
