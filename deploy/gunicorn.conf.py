# gunicorn config for the fastapi service. used inside the api container
# when running behind nginx.
import multiprocessing


bind = "0.0.0.0:8000"
worker_class = "uvicorn.workers.UvicornWorker"
# yolov5 is fairly heavy so a small worker count is fine; raise for cpu-bound nodes.
workers = max(1, multiprocessing.cpu_count() // 2)
timeout = 120
graceful_timeout = 30
keepalive = 5
accesslog = "-"
errorlog = "-"
