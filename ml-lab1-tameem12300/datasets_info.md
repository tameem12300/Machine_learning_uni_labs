# Датасеты для Лабораторной работы №1

## Инструкция по выбору датасета

Воспользуйтесь инструкцией и готовым кодом в Jupyter-ноутбуке с заданием на лабораторную работу (файл c расширением *.ipynb).

Номер варианта (и датасета) вычисляется по формуле: `(Student_ID - 1) % 8 + 1`, где `Student_ID` — порядковый номер студента в списке учета успеваемости.

## Список датасетов

### Вариант 1: US Air Carrier Market 2019
**Источник:** US Department of Transportation
**Ссылка:** https://raw.githubusercontent.com/markpolyak/datasets/refs/heads/main/data/aircarrier_market_us_2019.zip
**Описание:** Данные о рейсах авиакомпаний США за 2019 год: маршруты, пассажиропоток, грузооборот, доходы
**Загрузка:** `!wget <ссылка>`, затем `!unzip aircarrier_market_us_2019.zip`

### Вариант 2: Video Game Sales with Ratings
**Источник:** Kaggle
**Ссылка:** https://www.kaggle.com/datasets/rush4ratio/video-game-sales-with-ratings
**Описание:** Продажи видеоигр по регионам с оценками критиков и пользователей (Metacritic)
**Загрузка:** Kaggle → Download via cUrl

### Вариант 3: Titanic
**Источник:** Kaggle
**Ссылка:** https://www.kaggle.com/datasets/yasserh/titanic-dataset
**Описание:** Данные о пассажирах Титаника: выживаемость, класс, пол, возраст и др.
**Загрузка:** Kaggle → Download via cUrl

### Вариант 4: Adult Income (Census Income)
**Источник:** Kaggle / UCI Machine Learning Repository
**Ссылка:** https://www.kaggle.com/datasets/uciml/adult-census-income
**Описание:** Данные переписи населения США: демография, занятость, доход (>50K?)
**Загрузка:** Kaggle → Download via cUrl

### Вариант 5: Spotify Tracks Dataset
**Источник:** Kaggle
**Ссылка:** https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
**Описание:** Аудиохарактеристики треков Spotify: темп, энергия, жанр, популярность и др.
**Загрузка:** Kaggle → Download via cUrl

### Вариант 6: Melbourne Housing Market
**Источник:** Kaggle
**Ссылка:** https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market
**Описание:** Данные о продаже недвижимости в Мельбурне: цена, тип, район, площадь и др.
**Загрузка:** Kaggle → Download via cUrl

### Вариант 7: NYC Airbnb Listings
**Источник:** Kaggle
**Ссылка:** https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data
**Описание:** Объявления Airbnb в Нью-Йорке: цена, район, тип жилья, отзывы и др.
**Загрузка:** Kaggle → Download via cUrl

### Вариант 8: Airline Passenger Satisfaction
**Источник:** Kaggle
**Ссылка:** https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction
**Описание:** Удовлетворённость пассажиров авиакомпании: оценки сервиса, задержки рейсов, класс
**Загрузка:** Kaggle → Download via cUrl

---

## Примечания

1. Все датасеты находятся в открытом доступе
2. Датасеты с Kaggle скачиваются через команду cUrl: перейдите по ссылке → кнопка Download → «Download via» → cUrl → скопируйте команду в ячейку ноутбука
3. После загрузки проверьте формат файла (CSV с разделителем запятая или точка с запятой)
4. Если возникли проблемы с загрузкой, обратитесь к преподавателю
