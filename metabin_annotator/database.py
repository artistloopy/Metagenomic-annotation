from sqlalchemy import create_engine, Column, Integer, String, Sequence
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

Base = declarative_base()

class AnnotationDatabase(Base):
    __tablename__ = 'annotations'
    
    id = Column(Integer, Sequence('annotation_id_seq'), primary_key=True)
    bin_id = Column(String(50), nullable=False)
    annotation = Column(String(255), nullable=False)

    def __repr__(self):
        return f"<Annotation(bin_id='{self.bin_id}', annotation='{self.annotation}')>"

class DatabaseManager:
    def __init__(self, db_url):
        self.engine = create_engine(db_url)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def add_annotation(self, bin_id, annotation):
        session = self.Session()
        new_annotation = AnnotationDatabase(bin_id=bin_id, annotation=annotation)
        session.add(new_annotation)
        session.commit()
        session.close()

    def get_annotations(self, bin_id):
        session = self.Session()
        annotations = session.query(AnnotationDatabase).filter_by(bin_id=bin_id).all()
        session.close()
        return annotations

    def close(self):
        self.engine.dispose()