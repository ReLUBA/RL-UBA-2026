# Cómo subir tu proyecto

Cada grupo sube su propio proyecto final acá, con un Pull Request.

1. Forkeá este repo (o creá una rama si ya tenés acceso).
2. Creá una carpeta `proyectos/<nombre-del-grupo>/` (ej. `proyectos/grupo-7-pacman/`).
3. Adentro, un solo archivo `meta.json` con este formato (mirá `proyectos/_ejemplo/meta.json`):

```json
{
  "titulo": "Título del proyecto",
  "grupo": "Grupo 7",
  "resumen": "2-3 líneas: problema, algoritmo(s), resultado principal.",
  "repo": "https://github.com/usuario/repo-del-proyecto",
  "autores": ["Nombre Apellido", "Nombre Apellido"],
  "anio": 2026
}
```

4. Abrí un Pull Request a `main`. Cuando se mergea, el proyecto aparece solo en la landing (`/proyectos`).

No subas datos personales (mail, legajo) ni nada que no quieras público — este repo es público.
