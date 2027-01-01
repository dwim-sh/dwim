//! A readable column that narrows with the window and centers in wider ones.

use gtk4::{glib, prelude::*};

glib::wrapper! {
    /// A widget that gives its one child the column's width.
    pub struct Column(ObjectSubclass<imp::Column>)
        @extends gtk4::Widget,
        @implements gtk4::Accessible, gtk4::Buildable, gtk4::ConstraintTarget;
}

impl Column {
    /// A column around `child`.
    pub fn new(child: &impl IsA<gtk4::Widget>) -> Self {
        let column: Self = glib::Object::new();
        child.set_parent(&column);
        column
    }
}

mod imp {
    use gtk4::{
        Orientation, SizeRequestMode, Snapshot, glib, graphene, gsk, prelude::*,
        subclass::prelude::*,
    };

    /// The widest the child is laid out.
    const WIDTH: i32 = 704;

    /// The room left beside the child, both sides together.
    const MARGIN: i32 = 48;

    #[derive(Default)]
    pub struct Column;

    #[glib::object_subclass]
    impl ObjectSubclass for Column {
        const NAME: &'static str = "DwimColumn";
        type Type = super::Column;
        type ParentType = gtk4::Widget;
    }

    impl ObjectImpl for Column {
        fn dispose(&self) {
            if let Some(child) = self.obj().first_child() {
                child.unparent();
            }
        }
    }

    impl WidgetImpl for Column {
        fn request_mode(&self) -> SizeRequestMode {
            SizeRequestMode::HeightForWidth
        }

        fn measure(&self, orientation: Orientation, for_size: i32) -> (i32, i32, i32, i32) {
            let Some(child) = self.obj().first_child() else {
                return (0, 0, -1, -1);
            };
            if orientation == Orientation::Horizontal {
                let minimum = child.measure(orientation, -1).0 + MARGIN;
                (minimum, minimum.max(WIDTH + MARGIN), -1, -1)
            } else {
                child.measure(
                    orientation,
                    if for_size < 0 { WIDTH } else { width(for_size) },
                )
            }
        }

        fn size_allocate(&self, allocated_width: i32, height: i32, baseline: i32) {
            if let Some(child) = self.obj().first_child() {
                let width = width(allocated_width);
                let offset = (allocated_width - width) as f32 / 2.0;
                child.allocate(
                    width,
                    height,
                    baseline,
                    Some(gsk::Transform::new().translate(&graphene::Point::new(offset, 0.0))),
                );
            }
        }

        fn snapshot(&self, snapshot: &Snapshot) {
            if let Some(child) = self.obj().first_child() {
                self.obj().snapshot_child(&child, snapshot);
            }
        }
    }

    /// The child's width in a column this wide.
    fn width(allocated: i32) -> i32 {
        (allocated - MARGIN).clamp(0, WIDTH)
    }
}
