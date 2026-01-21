install:
	python -m pip install -r requirements.txt

index:
	python -m source.index

query:
	python -m source.query

up:
	docker-compose up -d

down:
	docker-compose down --rmi all