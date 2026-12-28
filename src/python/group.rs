//! Groups, which are used like dicts.

use super::*;

/// A group of datasets and of other groups. It is used like a dict.
#[pyclass(name = "Group", module = "torchhdf5", frozen, subclass)]
pub struct PyGroup {
    pub home: Arc<Home>,
    pub group: Group,
    pub way: Way,
}

#[pymethods]
impl PyGroup {
    /// The path of the group, or None if no name leads to it.
    #[getter]
    fn name(&self, py: Python<'_>) -> PyResult<Option<String>> {
        Ok(self.way.name(py)?.map(Cow::into_owned))
    }

    /// What is noted about the group, like a dict. See `Attributes`.
    #[getter]
    fn attrs(&self) -> PyAttributes {
        PyAttributes { home: self.home.clone(), attributes: self.group.attributes() }
    }

    /// The file that it is in.
    #[getter]
    fn file(&self, py: Python<'_>) -> PyResult<Py<PyFile>> {
        self.home.open(py, &self.way)
    }

    /// The group that it is in. For the first group of a file, that is this one itself.
    #[getter]
    fn parent(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        parent(py, &self.home, &self.way)
    }

    /// The place of this group, which can be an element or an attribute somewhere else in the file.
    #[getter(r#ref)]
    fn reference(&self) -> Reference {
        Reference::new(&self.home, &self.group.file, Pointer { address: self.group.address, region: None })
    }

    /// The names of what is in it: in the order in which they were given, if the file knows it, and otherwise sorted.
    fn keys(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        away(py, || self.group.names())
    }

    /// What is in it. A link that leads nowhere is None.
    fn values(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        Ok(self.items(py)?.into_iter().map(|(_, object)| object).collect())
    }

    /// The names, each with what it leads to.
    fn items(&self, py: Python<'_>) -> PyResult<Vec<(String, Py<PyAny>)>> {
        let item = |(name, object): (String, Option<Object>)| {
            // A link can lead nowhere.
            let Some(object) = object else { return Ok((name, py.None())) };
            let object = wrap(py, self.home.clone(), object, self.join(&name))?;
            Ok((name, object))
        };
        away(py, || self.group.entries())?.into_iter().map(item).collect()
    }

    /// The group or the dataset at a path, or what a reference leads to.
    fn __getitem__(&self, py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        match path.cast::<Reference>() {
            Ok(reference) => reference.get().open(py),
            Err(_) => self.item(py, path.extract()?),
        }
    }

    /// `group[path]`, or `default` if there is nothing. With `getclass`, it is the class of the object. With `getlink`, it is
    /// how the name leads there: `HardLink`, `SoftLink` or `ExternalLink`.
    #[pyo3(signature = (path, default=None, getclass=false, getlink=false))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        path: &str,
        default: Option<Bound<'py, PyAny>>,
        getclass: bool,
        getlink: bool,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let found = if getlink { self.link(py, path)? } else { self.find(py, path)? };
        match found {
            Some(found) if getclass => Ok(Some(found.get_type().into_any())),
            Some(found) => Ok(Some(found)),
            None => Ok(default),
        }
    }

    fn __contains__(&self, py: Python<'_>, path: &str) -> PyResult<bool> {
        Ok(away(py, || self.group.get(path))?.is_some())
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.keys(py)?.len())
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        PyList::new(py, self.keys(py)?)?.try_iter()
    }

    /// A group is something as long as its file is open, also if there is nothing in it.
    fn __bool__(&self) -> bool {
        !self.group.file.is_closed()
    }

    /// Calls a function with the path of everything below this group, until it returns something else than None, which is
    /// the answer. A group comes before what is in it, and otherwise the names are in order. See `walk` for the rest.
    fn visit<'py>(&self, py: Python<'py>, work: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
        for (path, _) in self.in_order(py)? {
            let answer = work.call1((path,))?;
            if !answer.is_none() {
                return Ok(Some(answer));
            }
        }
        Ok(None)
    }

    /// Does what `visit` does, for a function that also gets the group or the dataset itself.
    fn visititems<'py>(&self, py: Python<'py>, work: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
        for (path, object) in self.in_order(py)? {
            let way = self.join(&path);
            let answer = work.call1((path, wrap(py, self.home.clone(), object, way)?))?;
            if !answer.is_none() {
                return Ok(Some(answer));
            }
        }
        Ok(None)
    }

    /// Where the links that lead elsewhere lead: a path for each of their names, or a file and a path in it.
    fn links<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let links = PyDict::new(py);
        for link in away(py, || self.group.links())? {
            let name = crate::cursor::text(&link.name);
            match link.target {
                Target::Path(path) => links.set_item(name, path)?,
                Target::Other { file, path } => links.set_item(name, (file, path))?,
                Target::Object(_) | Target::Unknown(_) => {}
            }
        }
        Ok(links)
    }

    /// The paths of all groups and datasets below this one, each with its object, and those closer to it first. Links to
    /// other places are not followed. An object with several names comes once, or with `all_names` once for each name of a
    /// dataset.
    #[pyo3(signature = (*, all_names=false))]
    fn walk(&self, py: Python<'_>, all_names: bool) -> PyResult<Vec<(String, Py<PyAny>)>> {
        let (mut found, others) = away(py, || self.group.walk_all())?;
        if all_names && !others.is_empty() {
            let datasets = found.iter().filter_map(|(_, object)| match object {
                Object::Dataset(dataset) => Some((dataset.about.address, dataset.clone())),
                _ => None,
            });
            let datasets: HashMap<u64, Dataset> = datasets.collect();
            let others =
                others.into_iter().filter_map(|again| Some((again.path, datasets.get(&again.address)?.clone())));
            found.extend(others.map(|(path, dataset)| (path, Object::Dataset(dataset))));
        }
        found
            .into_iter()
            .map(|(path, object)| {
                let (way, object) = (self.join(&path), self.group.named(&path, object));
                Ok((path, wrap(py, self.home.clone(), object, way)?))
            })
            .collect()
    }

    /// Everything that `walk` finds, in memory: a dict for each group, with what `dataset[...]` is for each dataset.
    /// Many small datasets are read at the same time. A dataset with several names is the same tensor under each of them.
    ///
    /// With a list of paths, only these datasets and groups come, in a dict with the paths. `out` is such a dict with
    /// tensors, and each dataset is read into its tensor.
    #[pyo3(signature = (paths=None, *, out=None, threads=None))]
    fn load<'py>(
        &self,
        py: Python<'py>,
        paths: Option<Vec<String>>,
        out: Option<Bound<'py, PyDict>>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        match (paths, out) {
            (Some(_), Some(_)) => Err(PyTypeError::new_err("out has the paths already")),
            (None, Some(out)) => self.load_into(py, out, threads),
            (Some(paths), None) => {
                let want = |path: &String| self.want(Some(path.clone()));
                let whole = PyDict::new(py);
                let things = load_whole(py, &paths.iter().map(want).collect::<Vec<_>>(), threads)?;
                for (path, thing) in paths.into_iter().zip(things) {
                    whole.set_item(path, thing)?;
                }
                Ok(whole)
            }
            (None, None) => {
                let whole = load_whole(py, &[self.want(None)], threads)?;
                Ok(whole[0].clone().cast_into()?)
            }
        }
    }

    /// Makes a group, and those that it is in. With `track_order`, it knows in which order its names were given. If that is
    /// false, it does not know that of its attributes either.
    #[pyo3(signature = (name, track_order=None))]
    fn create_group(&self, py: Python<'_>, name: &str, track_order: Option<bool>) -> PyResult<Py<PyAny>> {
        away(py, || self.group.make_group(name, order_of(track_order)))?;
        self.item(py, name)
    }

    /// The group with this name, which is made if it is not there.
    fn require_group(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        match self.find(py, name)? {
            None => self.create_group(py, name, None),
            Some(group) if group.is_instance_of::<PyGroup>() => Ok(group.unbind()),
            Some(_) => Err(PyTypeError::new_err(format!("{name} is no group"))),
        }
    }

    /// Makes a dataset, with the arguments of h5py: from `data`, or with a `shape` and a `dtype`, full of `fillvalue`.
    ///
    /// `compression` is a level of gzip, or what `write` takes, which does the same with the names of this library. A dict
    /// becomes a table with a part for each name.
    ///
    /// `external` is for elements in files without any format: the path of one, or a list with a path, the first byte and
    /// how many bytes there are for each part. None stands for all that come.
    #[pyo3(signature = (
        name, shape=None, dtype=None, data=None, *, chunks=None, maxshape=None, compression=None, compression_opts=None,
        shuffle=None, fletcher32=None, fillvalue=None, attrs=None, track_order=None, **options,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn create_dataset<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        shape: Option<Bound<'py, PyAny>>,
        dtype: Option<&Bound<'py, PyAny>>,
        data: Option<&Bound<'py, PyAny>>,
        chunks: Option<Bound<'py, PyAny>>,
        maxshape: Option<Bound<'py, PyAny>>,
        compression: Option<&Bound<'py, PyAny>>,
        compression_opts: Option<&Bound<'py, PyAny>>,
        shuffle: Option<bool>,
        fletcher32: Option<bool>,
        fillvalue: Option<Bound<'py, PyAny>>,
        attrs: Option<&Bound<'py, PyDict>>,
        track_order: Option<bool>,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let more = how::more_of_h5py(options)?;
        let how = How {
            codec: how::codec(compression, compression_opts)?,
            chunks,
            shuffle,
            checksum: fletcher32.unwrap_or(false),
            is_table: true,
            kind: dtype.map(kind_of).transpose()?,
            most: maxshape.map(|most| axes(&most)).transpose()?,
            fill: fillvalue,
            forgets_order: track_order == Some(false),
            more,
        };
        self.make(py, name, data, shape.map(|shape| axes(&shape)).transpose()?, &how, attrs)?;
        self.item(py, name)
    }

    /// Makes a dataset whose elements are in other ones, as a `VirtualLayout` says. It also takes a dataset that `join` has
    /// made. What has no part has the `fillvalue`.
    #[pyo3(signature = (name, layout, fillvalue=None, track_order=None))]
    fn create_virtual_dataset<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        layout: &Bound<'py, PyAny>,
        fillvalue: Option<Bound<'py, PyAny>>,
        track_order: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        virtuals::make(self, name, layout, fillvalue, track_order == Some(false))?;
        self.item(py, name)
    }

    /// Makes a virtual dataset with a `with` block, which gives the `VirtualLayout` that is to be filled.
    #[pyo3(signature = (name, shape, dtype=None, maxshape=None, fillvalue=None))]
    fn build_virtual_dataset<'py>(
        slf: &Bound<'py, Self>,
        name: String,
        shape: &Bound<'py, PyAny>,
        dtype: Option<Bound<'py, PyAny>>,
        maxshape: Option<&Bound<'py, PyAny>>,
        fillvalue: Option<Bound<'py, PyAny>>,
    ) -> PyResult<virtuals::Building> {
        virtuals::Building::new(slf.as_any(), name, shape, dtype, maxshape, fillvalue)
    }

    /// The dataset with this name, which is made if it is not there. If it is, it has to have this shape, and a type to
    /// which this one can be converted, or exactly this type with `exact`.
    #[pyo3(signature = (name, shape, dtype, exact=false, **options))]
    fn require_dataset<'py>(
        slf: &Bound<'py, Self>,
        name: &str,
        shape: Bound<'py, PyAny>,
        dtype: Bound<'py, PyAny>,
        exact: bool,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let this = slf.get();
        let Some(found) = this.find(slf.py(), name)? else {
            return Ok(slf.call_method("create_dataset", (name, shape, dtype), options)?.unbind());
        };
        let Ok(dataset) = found.cast::<PyDataset>() else {
            return Err(PyTypeError::new_err(format!("{name} is no dataset")));
        };
        let about = dataset.get().now().about;
        let shape: Vec<u64> = axes(&shape)?;
        if about.shape() != shape {
            let text = format!("{name} has the shape {:?}, and not {shape:?}", about.shape());
            return Err(PyTypeError::new_err(text));
        }
        change::check_type(&about, &kind_of(&dtype)?, exact)
            .map_err(|text| PyTypeError::new_err(format!("{name} {text}")))?;
        Ok(found.unbind())
    }

    /// Writes a tensor, a number, a text, lists of them, or a dict of all these, which becomes a group. The arguments are
    /// those of `Writer.write`.
    #[pyo3(signature = (
        name, data=None, *, compression=None, level=None, chunks=None, shuffle=None, checksum=false, attrs=None,
        table=false, dtype=None, shape=None, maxshape=None, fillvalue=None,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn write<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        data: Option<&Bound<'py, PyAny>>,
        compression: Option<&Bound<'_, PyAny>>,
        level: Option<&Bound<'_, PyAny>>,
        chunks: Option<Bound<'py, PyAny>>,
        shuffle: Option<bool>,
        checksum: bool,
        attrs: Option<&Bound<'py, PyDict>>,
        table: bool,
        dtype: Option<&Bound<'py, PyAny>>,
        shape: Option<Bound<'py, PyAny>>,
        maxshape: Option<Bound<'py, PyAny>>,
        fillvalue: Option<Bound<'py, PyAny>>,
    ) -> PyResult<()> {
        let how = How {
            codec: codec(compression, level)?,
            chunks,
            shuffle,
            checksum,
            is_table: table,
            kind: dtype.map(kind_of).transpose()?,
            most: maxshape.map(|most| axes(&most)).transpose()?,
            fill: fillvalue,
            ..How::default()
        };
        self.make(py, name, data, shape.map(|shape| axes(&shape)).transpose()?, &how, attrs)
    }

    /// Adds rows at the end of a dataset. If it is not there, it is made, and these are its first rows. The arguments are
    /// those of `Writer.append`.
    #[pyo3(signature = (
        name, data, *, compression=None, level=None, chunks=None, shuffle=None, checksum=false, dtype=None,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn append(
        &self,
        name: &str,
        data: &Bound<'_, PyAny>,
        compression: Option<&Bound<'_, PyAny>>,
        level: Option<&Bound<'_, PyAny>>,
        chunks: Option<Bound<'_, PyAny>>,
        shuffle: Option<bool>,
        checksum: bool,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let codec = codec(compression, level)?;
        let kind = dtype.map(kind_of).transpose()?;
        let how = How { codec, chunks, shuffle, checksum, is_table: true, kind, ..How::default() };
        how.append(self, name, data)
    }

    /// Gives a name to something: `group["b"] = group["a"]` is one more name for the same dataset, a `SoftLink` or an
    /// `ExternalLink` leads somewhere else, and everything else is written, as with `write`.
    fn __setitem__(&self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set(name, value)
    }

    /// Removes a name. Once a dataset or a group has no name any more, other ones can have its room in the file.
    fn __delitem__(&self, py: Python<'_>, name: &str) -> PyResult<()> {
        if away(py, || self.group.target(name))?.is_none() {
            return Err(PyKeyError::new_err(name.to_string()));
        }
        away(py, || self.group.remove(name))
    }

    /// Does `group[name] = value` for all of these. They can be whatever a dict can be made of.
    #[pyo3(signature = (values=None, /, **named))]
    fn update(&self, values: Option<&Bound<'_, PyAny>>, named: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        attributes::each(values, named, |name, value| self.set(name, value))
    }

    /// Removes everything that is in this group.
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.keys(py)?.iter().try_for_each(|name| self.__delitem__(py, name))
    }

    /// Gives something another name, which can be in another group.
    #[pyo3(name = "move")]
    fn rename(&self, py: Python<'_>, source: &str, dest: &str) -> PyResult<()> {
        if away(py, || self.group.target(source))?.is_none() {
            return Err(PyKeyError::new_err(source.to_string()));
        }
        away(py, || self.group.rename(source, dest))
    }

    /// Copies a dataset or a group with everything in it. `source` is a path in this group, or something in any file. `dest`
    /// is a path in this group, or another group, which can be in another file. Then the copy has the same name there, or
    /// this `name`. Chunks are copied as they are, without unpacking.
    ///
    /// With `shallow`, groups in a group are empty. With `expand_soft`, what a link to a path leads to is copied, and not the
    /// link, and with `expand_external` the same for a link to another file.
    #[pyo3(signature = (source, dest, name=None, shallow=false, expand_soft=false, expand_external=false,
                        expand_refs=false, without_attrs=false))]
    #[expect(clippy::too_many_arguments)]
    fn copy(
        &self,
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        dest: &Bound<'_, PyAny>,
        name: Option<&str>,
        shallow: bool,
        expand_soft: bool,
        expand_external: bool,
        expand_refs: bool,
        without_attrs: bool,
    ) -> PyResult<()> {
        if expand_refs {
            return Err(Error::Unsupported("copies of what references lead to are not made yet".into()).into());
        }
        let how = Copying {
            is_shallow: shallow,
            follows_paths: expand_soft,
            follows_files: expand_external,
            has_no_attributes: without_attrs,
        };
        let path = source.extract::<String>().ok();
        let (object, own) = if let Ok(dataset) = source.cast::<PyDataset>() {
            let dataset = dataset.get();
            (Some(Object::Dataset(dataset.now())), dataset.way.name(py)?)
        } else if let Ok(group) = source.cast::<PyGroup>() {
            let group = group.get();
            (Some(Object::Group(group.group.clone())), group.way.name(py)?)
        } else {
            (None, path.as_deref().map(Cow::from))
        };
        let own = own.as_ref().and_then(|own| own.trim_end_matches('/').rsplit('/').next());
        let (group, name) = match dest.cast::<PyGroup>() {
            Ok(group) => match name.or(own).filter(|name| !name.is_empty()) {
                Some(name) => (group.get().group.clone(), name.to_string()),
                None => return Err(PyValueError::new_err("the copy needs a name")),
            },
            Err(_) => (self.group.clone(), dest.extract::<String>()?),
        };
        match (object, &path) {
            (Some(object), _) => away(py, || group.copy(&object, &name, how))?,
            (None, Some(path)) => {
                if away(py, || self.group.target(path))?.is_none() {
                    return Err(PyKeyError::new_err(path.clone()));
                }
                away(py, || group.copy_path(&self.group, path, &name, how))?;
            }
            (None, None) => return Err(PyTypeError::new_err("only a dataset, a group or its path can be copied")),
        }
        Ok(())
    }

    fn _on(&self, py: Python<'_>, device: Bound<'_, PyAny>) -> PyResult<PyGroup> {
        let Home { source, goal, options, file } = &*self.home;
        let goal = Goal::new(goal.library, Some(device))?;
        let home = Home { source: source.clone_ref(py), goal, options: options.clone(), file: file.clone() };
        Ok(PyGroup { home: Arc::new(home), group: self.group.clone(), way: self.way.clone() })
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Reopen<'py>> {
        reduce(py, &self.home, &self.group.file, &self.way)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let this = slf.get();
        let file = this.home.file.path().map_or("in memory".into(), |path| path.display().to_string());
        let class = slf.get_type().name()?;
        let about = if this.group.file.is_closed() {
            "closed".to_string()
        } else {
            format!("{} names", this.__len__(slf.py())?)
        };
        Ok(match this.way.name(slf.py())?.as_deref() {
            Some("/") => format!("<{class} {file}: {about}>"),
            name => format!("<{class} {}: {about}>", name.unwrap_or("without a name")),
        })
    }
}

impl PyGroup {
    /// The way to what has this path in the group.
    fn join(&self, path: &str) -> Way {
        self.way.join(&self.home, &self.group.file, path)
    }

    fn make(
        &self,
        py: Python<'_>,
        name: &str,
        data: Option<&Bound<'_, PyAny>>,
        shape: Option<Vec<usize>>,
        how: &How<'_>,
        attrs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        match (data, shape) {
            (None, Some(shape)) => how.declare(self, py, name, &shape)?,
            (Some(data), shape) => how.put(self, name, data, shape)?,
            (None, None) => how.put(self, name, py.None().bind(py), None)?,
        }
        let Some(attrs) = attrs else { return Ok(()) };
        let attributes = match away(py, || self.group.get(name))? {
            Some(Object::Dataset(dataset)) => dataset.attributes(),
            Some(Object::Group(group)) => group.attributes(),
            Some(Object::Datatype(named)) => named.attributes(),
            None => return Err(PyKeyError::new_err(name.to_string())),
        };
        PyAttributes { home: self.home.clone(), attributes }.update(Some(attrs), None)
    }

    /// What is below this group: each group before what is in it, and otherwise by name.
    fn in_order(&self, py: Python<'_>) -> PyResult<Vec<(String, Object)>> {
        let (mut found, others) = away(py, || self.group.walk_all())?;
        // A dataset with several names comes with the first one of them in this order.
        let mut first: HashMap<u64, String> = HashMap::new();
        for Again { path, address, .. } in others {
            match first.entry(address) {
                Entry::Occupied(mut known) if path.split('/').lt(known.get().split('/')) => _ = known.insert(path),
                Entry::Occupied(_) => {}
                Entry::Vacant(place) => _ = place.insert(path),
            }
        }
        for (path, object) in &mut found {
            if let Object::Dataset(dataset) = object
                && let Some(other) = first.remove(&dataset.about.address)
                && other.split('/').lt(path.split('/'))
            {
                *path = other;
            }
        }
        found.sort_by(|(one, _), (other, _)| one.split('/').cmp(other.split('/')));
        Ok(found.into_iter().map(|(path, object)| (path.clone(), self.group.named(&path, object))).collect())
    }

    pub fn want(&self, path: Option<String>) -> Wanted {
        Wanted { home: self.home.clone(), group: self.group.clone(), path, place: None }
    }

    /// The objects at some paths.
    fn objects(&self, py: Python<'_>, paths: &[String]) -> PyResult<Vec<Object>> {
        let file = &self.group.file;
        let find = || file.each(paths.len(), |i| self.group.get(&paths[i]));
        let found = away(py, || file.store.look(find))?;
        let object = |(object, path): (Option<Object>, &String)| match object {
            Some(Object::Datatype(_)) => Err(PyTypeError::new_err(format!("{path} is no dataset and no group"))),
            Some(object) => Ok(object),
            None => Err(PyKeyError::new_err(path.clone())),
        };
        found.into_iter().zip(paths).map(object).collect()
    }

    fn load_into<'py>(
        &self,
        py: Python<'py>,
        out: Bound<'py, PyDict>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let paths = out.keys().extract::<Vec<String>>()?;
        let dataset = |(object, path): (Object, &String)| match object {
            Object::Dataset(dataset) => Ok(dataset),
            _ => Err(PyTypeError::new_err(format!("{path} is no dataset"))),
        };
        let objects = self.objects(py, &paths)?.into_iter().zip(&paths);
        let datasets = objects.map(dataset).collect::<PyResult<Vec<_>>>()?;
        let mut views = out.values().iter().map(|out| View::of(&out)).collect::<PyResult<Vec<_>>>()?;
        let mut places = vec![];
        for ((path, dataset), view) in paths.iter().zip(&datasets).zip(&mut views) {
            let at = |text: String| PyValueError::new_err(format!("{path}: {text}"));
            let about = &dataset.about;
            let [column] = &about.columns[..] else { return Err(at("the elements have several parts".into())) };
            let whole: Vec<usize> = about.shape().iter().map(|&length| length as usize).chain(column.shape()).collect();
            if about.space.is_null || view.shape() != whole {
                return Err(at(format!("out has the shape {:?}, and the dataset has {whole:?}", view.shape())));
            }
            if view.is_swapped() {
                return Err(at("out has numbers in the other order of bytes".into()));
            }
            let ask = Ask { column: 0, dtype: Some(view.dtype()) };
            places.push((view.bytes_mut().map_err(|error| at(error.to_string()))?, ask));
        }
        let threads = threads_for(py, &datasets, threads);
        away(py, || load_many_into(&datasets, places, threads))?;
        Ok(out)
    }

    fn item(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        Ok(self.find(py, path)?.ok_or_else(|| PyKeyError::new_err(path.to_string()))?.unbind())
    }

    fn find<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let object = away(py, || self.group.get(path))?;
        object.map(|object| Ok(wrap(py, self.home.clone(), object, self.join(path))?.into_bound(py))).transpose()
    }

    /// The link with this path. The names in front of the last one lead to its group.
    fn link<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        match away(py, || self.group.target(path))? {
            None => Ok(None),
            Some(Target::Object(_)) => Ok(Some(Bound::new(py, HardLink)?.into_any())),
            Some(Target::Unknown(kind)) => {
                Err(Error::Unsupported(format!("{path} is a link of the unknown kind {kind}")).into())
            }
            Some(Target::Path(path)) => Ok(Some(Bound::new(py, SoftLink { path })?.into_any())),
            Some(Target::Other { file: filename, path }) => {
                Ok(Some(Bound::new(py, ExternalLink { filename, path })?.into_any()))
            }
        }
    }
}
