FROM node:20-alpine

WORKDIR /app

COPY package.json package-lock.json* /app/
RUN npm install

COPY index.html vite.config.js /app/
COPY src /app/src

EXPOSE 5173

CMD ["npm", "run", "dev"]

