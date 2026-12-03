FROM node:20-alpine AS build
WORKDIR /app
COPY package*.json ./
# uses the lockfile when present (commit package-lock.json!), falls back to install
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY . .
RUN npm run build

FROM nginx:1.27-alpine
# nginx image renders *.template files with envsubst at start-up (BACKEND_URL, API_KEY)
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
ENV BACKEND_URL=http://backend:8000 API_KEY=""
EXPOSE 80
